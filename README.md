# Human Metrics

Исследовательский прототип мультимодального обнаружения автоматизированного
воздействия на веб-интерфейсы. Система собирает указательную и
структурно-контекстную телеметрию, формирует признаки и выполняет
offline-классификацию с контролем групповой утечки данных и режима low-FPR.

## Состав проекта

- `apps/frontend` — интерфейс и сбор Pointer Events;
- `apps/backend` — NestJS/WebSocket API и хранение сессий в PostgreSQL;
- `packages/shared-types` — общие типы;
- `scripts` — построение выборок, извлечение признаков и оценка моделей;
- `config` — воспроизводимые параметры экспериментов;
- `tests` — модульные проверки Python-пайплайна.

## Быстрый запуск

Требуются Python 3.13, Node.js 20+, npm, Docker Desktop и PowerShell.

```powershell
git clone https://github.com/KinoGeroy/human-metrics.git
cd human-metrics
Copy-Item .env.example .env
Copy-Item .env.example apps/backend/.env
Copy-Item .env.example apps/frontend/.env.local
npm.cmd install
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose up -d db
npm.cmd --workspace apps/backend exec prisma generate
npm.cmd --workspace apps/backend exec prisma migrate deploy
```

Backend и frontend запускаются в отдельных терминалах:

```powershell
npm.cmd --workspace apps/backend run start:dev
npm.cmd --workspace apps/frontend run dev -- --host 0.0.0.0
```

Интерфейс: `http://localhost:5173`. API: `http://localhost:3000`.

Подробная инструкция: [docs/RUN_RU.md](docs/RUN_RU.md).
Публикация в GitHub: [docs/PUBLISH_RU.md](docs/PUBLISH_RU.md).

## Проверка кода

```powershell
npm.cmd --workspace apps/backend run build
npm.cmd --workspace apps/backend test -- --runInBand
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Экспериментальные данные

Сырые пользовательские сессии, CSV-выборки, обученные модели, сертификаты и
сгенерированные результаты намеренно не публикуются. Это предотвращает
раскрытие телеметрии и исключает попадание локальных артефактов в Git.

Для полного воспроизведения эксперимента необходимо самостоятельно поместить
входные данные в `packages/ml-engine/data/` согласно
`config/experiment.yaml`, после чего выполнить:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\verify.ps1
```

Результаты создаются локально в `artifacts/` и игнорируются Git.

## Ограничение области применения

Репозиторий содержит исследовательский прототип сбора телеметрии и
offline-оценки моделей. Готовый промышленный сервис автоматической блокировки
пользователей в заявленный результат не входит.
