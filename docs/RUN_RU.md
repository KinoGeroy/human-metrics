# Инструкция по локальному запуску

## 1. Требования

- Windows 10/11;
- PowerShell 5.1 или новее;
- Python 3.13;
- Node.js 20 или новее и npm;
- Docker Desktop с командой `docker compose`;
- свободные порты `5173`, `3000` и `5432`.

## 2. Получение проекта

```powershell
git clone https://github.com/KinoGeroy/human-metrics.git
cd human-metrics
```

## 3. Переменные окружения

Создайте локальные файлы из безопасного примера:

```powershell
Copy-Item .env.example .env
Copy-Item .env.example apps/backend/.env
Copy-Item .env.example apps/frontend/.env.local
```

При необходимости замените пароль PostgreSQL одновременно в `DATABASE_URL`
и `POSTGRES_PASSWORD`. Файлы `.env` не отслеживаются Git.

## 4. Установка зависимостей

```powershell
npm.cmd install
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 5. Запуск PostgreSQL

```powershell
docker compose up -d db
docker compose ps
```

Подготовьте Prisma-клиент и примените миграции:

```powershell
npm.cmd --workspace apps/backend exec prisma generate
npm.cmd --workspace apps/backend exec prisma migrate deploy
```

## 6. Запуск приложения

Откройте первый терминал:

```powershell
npm.cmd --workspace apps/backend run start:dev
```

Откройте второй терминал:

```powershell
npm.cmd --workspace apps/frontend run dev -- --host 0.0.0.0
```

После запуска:

- интерфейс — `http://localhost:5173`;
- backend API — `http://localhost:3000`;
- WebSocket — `ws://localhost:3000/api/ws`.

Для остановки базы:

```powershell
docker compose down
```

Команда `docker compose down -v` дополнительно удаляет локальный том базы и
все сохранённые в нём сессии.

## 7. Тесты

```powershell
npm.cmd --workspace apps/backend run build
npm.cmd --workspace apps/backend test -- --runInBand
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 8. Полный экспериментальный пайплайн

Публичный репозиторий не содержит сырых данных пользователей и ботов.
Подготовьте каталог `packages/ml-engine/data/` и поместите туда файлы,
указанные в `config/experiment.yaml`:

- `biometric_flat.csv`;
- `real_bot_sessions.csv`.

Для prospective-проверки дополнительно требуются:

- `prospective_human_sessions.csv`;
- `prospective_bot_sessions.csv`.

Затем выполните:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\verify.ps1
```

Пайплайн создаст каталог `artifacts/` с выборками, признаками, метриками,
моделями и графиками. Он исключён из Git.

## 9. Что запрещено добавлять в Git

Перед публикацией не добавляйте:

- `.env`, ключи и сертификаты;
- содержимое `packages/ml-engine/data/`;
- каталог `artifacts/`;
- модели `.pkl`, `.joblib`, `.onnx`;
- CSV с пользовательской телеметрией;
- документы, презентации, архивы и настройки IDE.

Проверка перед коммитом:

```powershell
git status --short
git diff --cached --name-only
```

