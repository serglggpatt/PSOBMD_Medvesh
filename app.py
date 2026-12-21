"""REST API для анализа одного отведения ЭКГ."""

import math
from typing import Literal

import uvicorn
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import config
from signal_processor import process_biosignal

app = FastAPI(
    title="Анализ ЭКГ · Вариант 8",
    description="Фильтрация ЭКГ, поиск зубцов Q, R и S и оценка формы комплекса QRS.",
    version="1.0.0",
)


class Event(BaseModel):
    q: int
    r: int
    s: int


class Features(BaseModel):
    qrs_count: int
    mean_qrs_amplitude: float | None
    qrs_asymmetry_index: float | None


class Analysis(BaseModel):
    status: Literal["success"]
    fs: float
    raw_signal: list[float]
    filtered_signal: list[float]
    detected_events: list[Event]
    calculated_features: Features


class AnalysisError(BaseModel):
    status: Literal["error"]
    detail: str


def error_response(code: int, detail: str):
    return JSONResponse(status_code=code, content={"status": "error", "detail": detail})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    field = exc.errors()[0]["loc"][-1]
    return error_response(422, f"Отсутствует или неверно задан параметр {field}.")


def parse_signal(content: bytes, column: int) -> list[float]:
    """Прочитать выбранный столбец числовой таблицы без заголовка."""
    rows = content.decode("utf-8-sig").splitlines()
    values = []
    width = None
    for number, line in enumerate(rows, start=1):
        if not line.strip():
            continue
        separator = next((sep for sep in (";", ",", "\t") if sep in line), None)
        fields = line.split(separator)
        if width is None:
            width = len(fields)
            if column >= width:
                raise ValueError(f"Столбец {column} отсутствует. В файле столбцов: {width}.")
        if len(fields) != width:
            raise ValueError(f"Строка {number}: число столбцов изменилось.")
        try:
            value = float(fields[column])
        except ValueError as exc:
            raise ValueError(f"Строка {number}: в столбце {column} ожидается число.") from exc
        if not math.isfinite(value):
            raise ValueError(f"Строка {number}: NaN и бесконечность недопустимы.")
        values.append(value)
    if not values:
        raise ValueError("Файл не содержит отсчётов.")
    return values


@app.get("/", summary="Проверить доступность сервера")
def index():
    return {"status": "ok", "docs": "/docs"}


@app.post(
    "/analyze",
    summary="Обработать запись ЭКГ",
    response_model=Analysis,
    responses={
        400: {"model": AnalysisError, "description": "Ошибка в данных файла"},
        413: {"model": AnalysisError, "description": "Слишком большой файл"},
        422: {"model": AnalysisError, "description": "Ошибка параметров запроса"},
    },
)
def analyze_signal(
    file: UploadFile = File(..., description="Файл TXT или CSV в UTF-8 без заголовка"),
    fs: float = Query(config.DEFAULT_FS, gt=2 * config.CUTOFF_HZ, description="Частота в Гц"),
    column: int = Query(0, ge=0, description="Номер столбца сигнала, начиная с нуля"),
):
    if not (file.filename or "").lower().endswith((".txt", ".csv")):
        return error_response(400, "Загрузите файл .txt или .csv.")
    content = file.file.read(config.MAX_FILE_BYTES + 1)
    if len(content) > config.MAX_FILE_BYTES:
        return error_response(413, "Размер файла превышает 5 МиБ.")
    try:
        raw = parse_signal(content, column)
        result = process_biosignal(raw, fs)
    except UnicodeDecodeError:
        return error_response(400, "Сохраните файл в кодировке UTF-8.")
    except ValueError as exc:
        return error_response(400, str(exc))
    return {"status": "success", "fs": fs, **result}


if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT)
