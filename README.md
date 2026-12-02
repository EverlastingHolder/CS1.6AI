# CS1.6AI — V2

Исследовательский проект визуального игрового агента для локального CS 1.6. Текущий этап — M−1, подэтап M−1.5: временной контракт среды. M−1.4 принят 2 декабря 2026 года (D-012). M−1.3 принят 1 декабря 2026 года; для локального управления выбран Shared Memory с опросом внутри очереди GoldSrc и резервом из `CL_CreateMove` (D-007).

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

Нужны запущенный Steam и установленная CS 1.6, отдельный HLDS в `work/cs16/server` с настроенным Metamod и AMX Mod X, LLVM-MinGW x86, x64 Rust MSVC с Windows SDK и HIP SDK 7.14.1. Используйте Developer PowerShell или настроенное MSVC-окружение. `HIP_PATH` и `ROCM_PATH` должны указывать на используемый SDK, а его `bin` должен быть доступен в `PATH`. Сборка использует `Cargo.lock` и `--locked`. Если LLVM-MinGW установлен вне стандартного пути в `work/vision-rust-tools`, передайте путь к `i686-w64-mingw32-gcc.exe` через `-Compiler`.

```powershell
.\scripts\Build-Capture.ps1
.\scripts\Test-Capture.ps1 -GamePath 'C:\path\to\hl.exe' -Frames 100
.\scripts\Test-Capture.ps1 -GamePath 'C:\path\to\hl.exe' -Frames 100 -VerifyPixels
```

Обычная проверка передаёт кадры через GPU. `-VerifyPixels` читает один и тот же кадр через D3D12-путь V1 и HIP-путь V2, проверяет альфа-канал и сравнивает хеши всех байтов. Тест использует локальный сервер на UDP 27033, мост на TCP 27034 и временный каталог `work/v2/tmp`. Если скрипт запустил HLDS сам, он завершает его при выходе. Перед тестом закройте существующий `hl.exe`. Во время прогона игровое окно должно продолжать отрисовку в оконном режиме.

Локальный прогон с управлением через Shared Memory запускается с `-ControlMatrix shm -ProfileDirectory work/v2/shm-check`. Используйте новый каталог профиля на каждый запуск. Клиент опрашивает SHM через очередь GoldSrc и при сбое до конца сеанса возвращается к опросу из `CL_CreateMove`. [Регрессия SHM и диагностика резерва](docs/ENVIRONMENT-CONTROL.md#штатное-использование-shm)

Фактические результаты и версии проверенного окружения приведены в [приёмке M−1](docs/M-1.md). V1 сохранена в `master` и `codex/ppo-training` на коммите `d86be603aa3681bb3170692f9ae48f1e8ff22e82`. [Контракт захвата](docs/CAPTURE.md)

Методика диагностики и результаты профилирования под GPU-нагрузкой приведены в [отчёте M−1.1](docs/CAPTURE-PERFORMANCE.md).
Проверка временной связи действий, кадров и игровой телеметрии описана в [отчёте M−1.2](docs/ENVIRONMENT-TIMING.md).

План исправления временной согласованности и критерии итоговой приёмки M−1.3–M−1.6: [ENVIRONMENT-PLAN.md](docs/ENVIRONMENT-PLAN.md). Актуальный статус: [ROADMAP.md](docs/ROADMAP.md).

Новый серверный плагин и TCP v2 выбираются только флагом `-ModularAimTraining`; без него используется контрольный `aim_hall.sma`. Сборка, контракт, команды игровых проверок и сравнительные данные для приёмки M−1.4.5: [результаты M−1.4.4](docs/ENVIRONMENT-M14-RESULTS.md). M−1.4 принят; v2 — основная база дальнейшей разработки. Переключение default предстоит проверить отдельно на Windows; для M−1.5 пока явно указывайте -ModularAimTraining. [Начальный аудит временного контракта](docs/ENVIRONMENT-CONTRACT.md).

Исправления замечаний Terminal/CONTROL и границ серверных компонентов, регрессионные тесты и повторные Windows-проверки: [отчёт архитектурного ревью](docs/ENVIRONMENT-M14-REVIEW-FIXES.md).
