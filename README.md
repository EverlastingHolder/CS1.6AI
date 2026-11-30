# CS1.6AI — V2

Исследовательский проект визуального игрового агента для локального CS 1.6. Текущий этап — M−1: выделение игровой среды и GPU-захвата без нейросети.

## Структура

- capture/native — проверенный x86 OpenGL/D3D11 hook, запуск локального клиента и диагностические инструменты.
- capture/receiver — x64 D3D11/D3D12-приёмник, подготовка BGRA8, экспорт разделяемого ресурса.
- capture/hip — импорт D3D12 в HIP, синхронное копирование в память потребителя, диагностический клиент hip-smoke.
- environment/server — локальный HLDS, исходники AMX Mod X, карты и конфигурации.
- environment/bridge — контракт aim_hall, TCP и телеметрия без reward.
- agent — место для будущего проектирования, без реализации.
- third-party/cubecl-hip-sys — сохранённые патченные HIP bindings из V1, без CubeCL runtime/Burn.
- scripts — сборка и проверка захвата.
- work — локальное окружение и данные, вне Git.

## Запуск (Windows)

Нужны Steam и установленная CS 1.6, локальный HLDS и AMX Mod X в work/cs16/server, прежний MinGW x86 (или явный путь к компилятору), x64 Rust MSVC с Windows SDK и HIP SDK 7.14.1 (ROCM_PATH/HIP_PATH). Использовать Developer PowerShell или настроенное MSVC окружение. Старые локальные инструменты можно сохранить в work/. Cargo.lock нового workspace создаётся первой сборкой; после проверки его следует закоммитить.

```powershell
.\scripts\Build-Capture.ps1
.\scripts\Test-Capture.ps1 -GamePath 'C:\path\to\hl.exe' -Frames 100
.\scripts\Test-Capture.ps1 -GamePath 'C:\path\to\hl.exe' -Frames 100 -VerifyPixels
````

Обычная проверка не скачивает пиксели через CPU. -VerifyPixels диагностически читает один кадр из HIP для базовой проверки BGRA8. Клиент запускается на локальном сервере (UDP 27033), мост TCP 27034. Не сворачивать окно. Перед тестом закрыть существующий hl.exe. Сборка и live-проверки V2 ещё не выполнены на Windows; пути и команды требуют проверки на целевой машине.

Подробнее: [подготовительный этап](docs/M-1.md), [контракт захвата](docs/CAPTURE.md). V1 сохранена в master/codex/ppo-training на коммите d86be603aa3681bb3170692f9ae48f1e8ff22e82.
