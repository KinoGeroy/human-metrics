# Публикация репозитория в GitHub

Локальный репозиторий уже содержит ветку `main`, первый коммит и remote:

```text
https://github.com/KinoGeroy/human-metrics.git
```

## 1. Создание пустого репозитория

Войдите в GitHub под пользователем `KinoGeroy` и создайте репозиторий:

- имя — `human-metrics`;
- видимость — Public;
- **не добавляйте** README, `.gitignore` или лицензию;
- не создавайте начальный коммит через сайт.

Адрес после создания:

```text
https://github.com/KinoGeroy/human-metrics
```

## 2. Публикация

Откройте PowerShell:

```powershell
cd "C:\Users\RuSHE\OneDrive\Рабочий стол\DipMission\human-metrics-public"
git push -u origin main
```

Если Git запросит авторизацию, войдите через браузер или используйте
персональный токен GitHub вместо пароля.

## 3. Проверка

После push откройте:

```text
https://github.com/KinoGeroy/human-metrics
```

На главной странице должны отображаться `README.md`, каталоги `apps`,
`scripts`, `config`, `tests` и `docs`. Каталогов `artifacts`, `data`,
`node_modules`, файлов `.env`, CSV, моделей и документов там быть не должно.

QR-код на 13-м слайде ведёт на этот же адрес.
