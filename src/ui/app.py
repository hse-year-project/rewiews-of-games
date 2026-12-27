import os
from typing import Any

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
PUBLIC_URL = os.environ.get("API_PUBLIC_URL", API_URL)  # for links opened in the browser
PAGE = 10
WEEKS = {"last_share": "Прошлая неделя", "share": "Прогноз"}
COLORS = ["#84b9f3", "#257de0"]  # one hue, two steps: before → after
ERRORS = {
    401: "Войдите заново",
    403: "Нужна роль admin",
    404: "Не найдено",
    503: "Модель не загружена",
}

st.set_page_config(page_title="Прогноз тем отзывов Steam", layout="wide")


def call(method: str, path: str, **kwargs: Any) -> httpx.Response:
    token = st.session_state.get("token")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        return httpx.request(method, API_URL + path, headers=headers, timeout=30, **kwargs)
    except httpx.HTTPError as error:
        st.error(f"Сервис недоступен ({API_URL}): {error}")
        st.stop()


def show_error(response: httpx.Response) -> None:
    if response.status_code == 401:
        st.session_state.pop("token", None)
    detail = response.json().get("detail", response.text)
    if isinstance(detail, list):  # 422: FastAPI's list of invalid fields
        detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in detail)
    hint = ERRORS.get(response.status_code, "")
    st.error(f"{response.status_code} {hint}: {detail}")


def flash() -> None:
    """The success message of the action before the last rerun."""
    if message := st.session_state.pop("flash", None):
        st.success(message)


def done(message: str) -> None:
    st.session_state.flash = message
    st.rerun()


def get(path: str, **params: Any) -> Any:
    response = call("GET", path, params={k: v for k, v in params.items() if v is not None})
    if response.is_success:
        return response.json()
    show_error(response)
    return None


def dumbbell(items: pd.DataFrame) -> alt.LayerChart:
    """Last week → forecast per review type, highest forecast first."""
    order = items["type"].tolist()
    y = alt.Y("type:N", sort=order, title=None, axis=alt.Axis(labelLimit=360))
    rule = (
        alt.Chart(items)
        .mark_rule(color="#c4c4c4", strokeWidth=2)
        .encode(x="last_share:Q", x2="share:Q", y=y)
    )
    points = items.melt(id_vars=["type", "change"], value_vars=list(WEEKS), value_name="value")
    points["week"] = points["variable"].map(WEEKS)
    dots = (
        alt.Chart(points)
        .mark_circle(size=110, opacity=1, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("value:Q", title="Доля отзывов игры, %"),
            y=y,
            color=alt.Color(
                "week:N",
                scale=alt.Scale(domain=list(WEEKS.values()), range=COLORS),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("type:N", title="Тип"),
                alt.Tooltip("week:N", title="Неделя"),
                alt.Tooltip("value:Q", title="Доля, %", format=".2f"),
                alt.Tooltip("change:Q", title="Изменение, п.п.", format="+.2f"),
            ],
        )
    )
    return (rule + dots).properties(height=28 * len(items) + 40)


def show_prediction(prediction: dict[str, Any], names: dict[int, str], top: int) -> None:
    items = pd.DataFrame(prediction["items"])
    items[["share", "last_share", "change"]] *= 100
    game = names.get(prediction["appid"], prediction["appid"])
    st.subheader(f"{game}: неделя с {prediction['forecast_week']}")
    st.caption(f"Прогноз №{prediction['id']} · модель {prediction['model_version']}")
    st.altair_chart(dumbbell(items.head(top)), width="stretch")
    st.dataframe(
        items,
        hide_index=True,
        column_config={
            "type": "Тип отзыва",
            "share": st.column_config.NumberColumn("Прогноз, %", format="%.2f"),
            "last_share": st.column_config.NumberColumn("Прошлая неделя, %", format="%.2f"),
            "change": st.column_config.NumberColumn("Изменение, п.п.", format="%+.2f"),
        },
    )


def sidebar() -> None:
    st.header("Вход")
    if st.session_state.get("token"):
        st.write(f"Вы вошли как **{st.session_state.username}**")
        if st.button("Выйти"):
            st.session_state.pop("token")
            st.rerun()
    else:
        with st.form("login"):
            username = st.text_input("Логин")
            password = st.text_input("Пароль", type="password")
            if st.form_submit_button("Войти"):
                response = call(
                    "POST", "/auth/token", json={"username": username, "password": password}
                )
                if response.is_success:
                    st.session_state.token = response.json()["access_token"]
                    st.session_state.username = username
                    st.rerun()
                show_error(response)
    health = call("GET", "/health").json()
    st.caption(f"API: {PUBLIC_URL}  \nМодель: {health['model'] or 'не загружена'}")


def about() -> None:
    info = get("/info")
    if info is None:
        return
    st.write(info["description"])
    st.markdown(f"**Цель:** {info['target']}  \n**Метрика:** {info['metric']}")
    model = info["model"]
    if model:
        metrics = model["metrics"]
        st.markdown(f"**Модель {model['version']}**, данные до {model['data_until']}")
        columns = st.columns(4)
        r2 = f"{metrics['r2_vs_naive']:.3f}"
        columns[0].metric("$R^2$ против наивного прогноза", r2)
        columns[1].metric("Взвешенная RMSE, п.п.", f"{metrics['rmse'] * 100:.2f}")
        columns[2].metric("Игр", model["games"])
        columns[3].metric("Рядов (игра × тип)", model["series"])
        st.caption(f"Бэктест на последних {metrics['backtest_weeks']} неделях, на неделю вперёд")
    st.markdown(f"Документация API: [{PUBLIC_URL}/docs]({PUBLIC_URL}/docs)")


def forecast(names: dict[int, str]) -> None:
    if not names:
        st.info("Модель не загружена: прогнозировать нечего")
        return
    appid = st.selectbox("Игра", list(names), format_func=lambda a: f"{names[a]} ({a})")
    top = st.slider("Типов на графике", 5, 45, 15)
    logged_in = bool(st.session_state.get("token"))
    if st.button("Сделать прогноз", type="primary", disabled=not logged_in):
        response = call("POST", "/forward", json={"appid": appid})
        if response.is_success:
            st.session_state.forecast = response.json()
        else:
            show_error(response)
    if not logged_in:
        st.info("Войдите, чтобы делать прогнозы")
    if st.session_state.get("forecast"):
        show_prediction(st.session_state.forecast, names, top)


def history(names: dict[int, str]) -> None:
    if not st.session_state.get("token"):
        st.info("Войдите, чтобы видеть историю")
        return
    flash()
    left, right = st.columns(2)
    choices = [None, *names]
    appid = left.selectbox(
        "Игра", choices, format_func=lambda a: "Все игры" if a is None else names[a], key="h_game"
    )
    page_number = right.number_input("Страница", min_value=1, value=1, step=1)
    page = get("/history", limit=PAGE, offset=(page_number - 1) * PAGE, appid=appid)
    if page is None:
        return
    pages = max(1, -(-page["total"] // PAGE))
    st.caption(f"Прогнозов: {page['total']} · страница {page_number} из {pages}")
    if page["items"]:
        rows = [
            {
                "№": p["id"],
                "Игра": names.get(p["appid"], p["appid"]),
                "Неделя": p["forecast_week"],
                "Модель": p["model_version"],
                "Создан": p["created_at"][:19].replace("T", " "),
                "Главный тип": p["items"][0]["type"],
            }
            for p in page["items"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        chosen = st.selectbox("Открыть прогноз", [p["id"] for p in page["items"]])
        prediction = next(p for p in page["items"] if p["id"] == chosen)
        show_prediction(prediction, names, top=15)
    with st.expander("Удалить историю"):
        sure = st.checkbox("Да, удалить все прогнозы")
        if st.button("Удалить", disabled=not sure):
            response = call("DELETE", "/history")
            if response.is_success:
                done(f"Удалено прогнозов: {response.json()['deleted']}")
            else:
                show_error(response)


def models() -> None:
    flash()
    versions = get("/models")
    if versions is None:
        return
    rows = [
        {
            "Версия": v["version"],
            "Активна": v["is_active"],
            "Данные до": v["data_until"],
            "R² против наивного": v["metrics"]["r2_vs_naive"],
            "RMSE, п.п.": v["metrics"]["rmse"] * 100,
            "Деревьев": v["params"]["trees"],
            "Обучена": v["trained_at"][:16].replace("T", " "),
        }
        for v in versions
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    version = st.selectbox("Версия", [v["version"] for v in versions])
    if st.button("Сделать активной"):
        response = call("POST", f"/models/{version}/activate")
        if response.is_success:
            done(f"{version} теперь обслуживает /forward")
        else:
            show_error(response)


def stats() -> None:
    data = get("/stats")
    if data is None:
        return
    st.caption(f"Всего вызовов: {data['calls']}")
    frame = pd.DataFrame(data["routes"])
    if frame.empty:
        return
    frame[["client_errors", "server_errors"]] *= 100
    st.dataframe(
        frame,
        hide_index=True,
        column_config={
            "method": "Метод",
            "route": "Маршрут",
            "calls": "Вызовов",
            "client_errors": st.column_config.NumberColumn("4xx, %", format="%.1f"),
            "server_errors": st.column_config.NumberColumn("5xx, %", format="%.1f"),
            "p50_ms": st.column_config.NumberColumn("p50, мс", format="%.1f"),
            "p90_ms": st.column_config.NumberColumn("p90, мс", format="%.1f"),
            "p99_ms": st.column_config.NumberColumn("p99, мс", format="%.1f"),
        },
    )


with st.sidebar:
    sidebar()

st.title("Прогноз тем отзывов Steam")
games = call("GET", "/games")
names = {g["appid"]: g["name"] or str(g["appid"]) for g in games.json()} if games.is_success else {}
pro = call("GET", "/models").status_code == 200  # /models and /stats exist only in pro

tabs = ["Прогноз", "История", "О сервисе"] + (["Модели", "Статистика"] if pro else [])
views = st.tabs(tabs)
with views[0]:
    forecast(names)
with views[1]:
    history(names)
with views[2]:
    about()
if pro:
    with views[3]:
        models()
    with views[4]:
        stats()
