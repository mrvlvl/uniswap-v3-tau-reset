# Приложение к whitepaper о Tau-Reset

[English PDF](../output/pdf/tau-reset-whitepaper.pdf) · [Markdown](whitepaper.md) · [Исходник LaTeX](whitepaper.tex) · [Протокол расчёта](../docs/backtesting_protocol.md) · [Математическая модель](../docs/mathematical_model.md)

## Сборка

[Текст отчёта](whitepaper.md) свёрстан на пяти страницах A4. Для сборки нужны XeLaTeX, пакеты `geometry`, `fontspec`, `babel`, `amsmath`, `unicode-math`, `booktabs`, `graphicx`, `hyperref` и шрифты Latin Modern. Готовый PDF набран шрифтами Times New Roman и STIX Two Math. Сборка также поддерживает Liberation Serif для текста и Latin Modern Math для формул.

Из корня проекта выполните:

```sh
build_dir="$(mktemp -d)"
mkdir -p output/pdf
xelatex -halt-on-error -interaction=nonstopmode -jobname=tau-reset-whitepaper \
  -output-directory="$build_dir" report/whitepaper.tex
xelatex -halt-on-error -interaction=nonstopmode -jobname=tau-reset-whitepaper \
  -output-directory="$build_dir" report/whitepaper.tex
cp "$build_dir/tau-reset-whitepaper.pdf" output/pdf/tau-reset-whitepaper.pdf
```

Четыре векторные иллюстрации для сборки находятся в [preview/](preview/). Как построить их заново по результатам экспериментов, описано в [инструкции к рисункам](preview/README.md).

## Связь с прогонами

| Артефакт PDF | Данные и расчёт |
|---|---|
| Рис. 1–4 | [Источники по панелям и код отрисовки](preview/README.md) |
| Табл. 1. Сентябрь 2024 г. | [Таблица 2 Urusov et al.](https://arxiv.org/abs/2505.15338v2) и [штатный Fractal на ончейн-свопах](../experiments/results/fractal_onchain_september_2024/table2_builtin.csv) |
| Табл. 2. Вклад допущений, USDC | [Переход от публикации к штатному прогону](../experiments/results/fractal_onchain_september_2024/table2_fee_bridge.csv), [контроль по участкам свопов](../experiments/results/fractal_onchain_september_2024/table2_fee_bridge.json) и [разделение переоценки запасов и фиксации ликвидности](../experiments/results/urusov_tables/table2_fee_attribution.csv) |
| Табл. 3–4. Линейная ширина и окно с 11 сентября | [Калибровка](../experiments/results/single_range_linear_2026/calibration.csv), [метрики по окнам](../experiments/results/single_range_linear_2026/window_metrics.csv), [сопоставимые показатели активных и пассивных позиций](figures/window_metrics.csv) |
| Табл. 5–6. Ширина по GARCH | [Выбор коэффициента для немедленного переноса](../experiments/results/exit_widths_2026/calibration.csv), [совместная калибровка с буферами](../experiments/results/garch_buffer_joint_grid_2026/calibration.csv), [границы при открытии](../experiments/results/garch_buffer_joint_grid_2026/moves.csv) и [контроль при одинаковом коэффициенте](../experiments/results/garch_buffer_ablation_2026/comparison.csv) |
| Табл. 7–8. Девять стратегий и рыночные режимы | [Метрики всех 90 портфелей](figures/window_metrics.csv) и [их расчёт](build_figures.py) по дневным оценкам [линейных](../experiments/results/single_range_linear_2026/daily_linear.csv), [GARCH](../experiments/results/garch_buffer_joint_grid_2026/daily.csv) и [пассивных](../experiments/results/exit_widths_2026/daily.csv) портфелей |

[Скрипт проверки](research_tables.py) строит все восемь таблиц из сохранённых CSV. Из корня проекта запустите

```sh
.venv/bin/python report/research_tables.py --check
```

Без `--check` скрипт печатает таблицы в Markdown. Для каждой из шести активных стратегий он заново выбирает параметры перед каждым из десяти тестов, сверяет их с фактическим прогоном и проверяет доходность, дневную просадку и коэффициент Шарпа всех 90 портфелей. Для таблицы 8 сначала вычисляется простая доходность каждого дня внутри своего окна, затем берётся среднее по дням соответствующего режима.

Для таблицы 4 выбрано окно рисунка 2. Обе калибровки с буферами дали одинаковую ширину при разных моментах переноса. На этом примере удобно проверить влияние задержки. Окно выбрано после просмотра результатов. В таблицах 3 и 5 косая черта отделяет ширину от задержки. Для ценового буфера единица задержки соответствует 10 USDC, для таймера — одной минуте. Ноль означает немедленный сигнал.

Чистая доходность показывает результат после издержек. Просадка измеряет наибольшее снижение капитала от предшествующего максимума, а коэффициент Шарпа сопоставляет среднюю дневную доходность с её изменчивостью. На 30 днях годовой пересчёт чувствителен к отдельным наблюдениям, поэтому стратегии сравниваем по доходности за само окно. Оборот, комиссии и расходы позволяют отделить затраты на переносы от дохода LP.

Для сопоставимости просадка и Sharpe в таблицах 4 и 7 рассчитаны по дневным оценкам всех портфелей. Для buy & hold из 100% WETH дневной капитал равен удвоенному капиталу buy & hold 50/50 за вычетом стартового 1 млн USDC. Конечная оценка совпадает с [независимой выгрузкой buy & hold 100% WETH](../experiments/results/buffers_2026/down_buffers/walk_forward.json). Формула годовой доходности в CSV — \((1+R_{30})^{365/30}-1\). Комиссии V2 уже отражены в резервах, поэтому столбец отдельных LP-комиссий для неё пуст.

Подробные выводы формул, округление тиков, расчёт издержек и переоценка приведены в [математической модели](../docs/mathematical_model.md) и [протоколе](../docs/backtesting_protocol.md). Размеры окон, границы блоков, адреса пулов, исходные контрольные суммы и этапы очистки приведены в [описании данных](../data/README.md) и [выгрузке проверок архива](../experiments/results/ethereum/data_provenance.json).

## Повторное извлечение событий для рисунка 1

Готовые короткие выписки находятся в [inputs/](inputs/). Чтобы заново извлечь их, подготовьте [сентябрьский архив и входы авторов](../README.md#september-2024-replication-and-diagnostics) и [проверенный архив Ethereum](../README.md#recompute-all-ten-windows-from-ethereum-data). Затем выполните из корня проекта:

```sh
uv sync --locked --extra paper --python 3.12
PYTHONPATH=src:experiments .venv/bin/python report/extract_episodes.py \
  /tmp/urusov-source /tmp/data_1st_05_p7.csv
```

Скрипт сопоставляет сентябрьскую сделку по хешу транзакции, отметке времени и суммам токенов. Он восстанавливает состояние непосредственно перед её логом. Ноябрьские фрагменты получаются из повторного запуска трёх стратегий с параметрами из [сохранённого теста](../experiments/results/buffers_2026/down_buffers/holdout.json). Код проверяет совпадение итогового капитала до цента.
