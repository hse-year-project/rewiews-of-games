# Сервис прогноза типов отзывов Steam

Сервис прогнозирует, о чём игроки будут писать в отзывах на игру на следующей неделе. Для каждого из 45 типов отзывов (темы BERTopic, например «Cheaters, bots and bans») он выдаёт долю этого типа среди отзывов игры с типом.

Сервис состоит из трёх частей:

- **API** на FastAPI ([src/service/](src/service/)): JWT-авторизация, роли `user` и `admin`, история прогнозов, версии модели, статистика запросов.
- **База** — тот же Postgres, что у проекта. Сервис хранит свои таблицы в отдельной схеме `service` (миграции Alembic в [migrations/](migrations/)).
- **Веб-интерфейс** на Streamlit ([src/ui/app.py](src/ui/app.py)): вход, прогноз с графиком, история, версии модели, статистика.

Веса модели лежат в [data/weights/](data/weights/).

## Запуск

1. Скопируйте шаблон настроек и заполните в `.env` переменные `PG_PASSWORD`, `JWT_SECRET` и `API_PASSWORD`:

   ```sh
   cp .env.example .env
   python -c "import secrets; print(secrets.token_urlsafe(48))" 
   ```

2. Запустите контейнеры:

   ```sh
   docker compose up -d --build
   ```

   При старте API само применяет миграции, создаёт администратора `API_USER` / `API_PASSWORD` и загружает модель.

| Что | Адрес |
|---|---|
| Интерфейс | http://localhost:8501 |
| Документация API (Swagger) | http://localhost:8000/docs |
| Проверка готовности | http://localhost:8000/health |

## Основные маршруты

| Маршрут | Доступ | Что делает |
|---|---|---|
| `POST /auth/token` | все | выдаёт JWT по логину и паролю |
| `POST /forward` | с токеном | прогноз для игры на следующую неделю; сохраняется в историю |
| `GET /history` | с токеном | история прогнозов с `limit`, `offset` и `appid` |
| `DELETE /history` | admin | очищает историю |
| `GET /models`, `POST /models/{version}/activate` | все / admin | версии модели и переключение между ними |
| `GET /stats` | все | число вызовов, доли ошибок и время ответа p50 / p90 / p99 |

## Новая версия модели

```sh
uv run python -m src.models.registry
```

Перезапустите API (`docker compose restart api`) и включите новую версию через `POST /models/{version}/activate` или на вкладке «Модели».

## Тесты

```sh
uv run pytest tests/service tests/test_registry.py
uv run ruff check src/service src/ui migrations
uv run mypy
```
