"""REST API для анализа одного отведения ЭКГ."""

import uvicorn
from fastapi import FastAPI

import config

app = FastAPI(
    title="Анализ ЭКГ · Вариант 8",
    description="Фильтрация ЭКГ, поиск зубцов Q, R и S и оценка формы комплекса QRS.",
    version="1.0.0",
)


@app.get("/", summary="Проверить доступность сервера")
def index():
    return {"status": "ok", "docs": "/docs"}


if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT)
