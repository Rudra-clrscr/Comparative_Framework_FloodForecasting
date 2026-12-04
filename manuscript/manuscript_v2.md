# Accuracy and Computational Cost of Machine- and Deep-Learning Models for Daily Streamflow Forecasting: An Equal-Input Comparison Against a Persistence Baseline

# Precisión y costo computacional de modelos de aprendizaje automático y profundo para el pronóstico diario de caudales: una comparación con entradas idénticas frente a una referencia de persistencia

Rudra Pratap Singh, Mannya Mittal, Harsh Sharma, Juhi Chaudhary
Department of Computer Science & Engineering, Shri Ram Murti Smarak College of Engineering and Technology (SRMS CET), Dr. A.P.J. Abdul Kalam Technical University, Lucknow, India [keep the full address, e-mails and ORCIDs from the original manuscript]

---

## Abstract

Organisations that run flood-forecasting services must choose between forecasting models that differ in
accuracy and in the cost of training and running them. We compare two tree ensembles (Random Forest, XGBoost)
and three recurrent neural networks (GRU, LSTM, and an LSTM with a static-attribute embedding, ME-LSTM) for
one-day-ahead daily streamflow forecasting with the Caravan dataset. Every model uses the same inputs, the same
30 training basins and the same evaluation days. Each model is run with meteorological forcing only and with
forcing plus the previous day's observed streamflow. Models are scored on 1,000 randomly drawn held-out basins
and compared with two baselines: persistence (tomorrow equals today) and day-of-year climatology. Forcing-only
models reach a median Nash–Sutcliffe efficiency (NSE) of 0.338–0.402, below persistence (0.682). With past
streamflow, all five models reach a median NSE of 0.759–0.775 and beat persistence in 66–73% of held-out basins.
No model family leads: the spread between them is smaller than the seed-to-seed variation of a single neural
network. Persistence remains better on the Kling–Gupta efficiency (0.840 vs 0.764–0.798) and on the volume of the
highest 2% of flows, which all models underestimate by 22–30%. Costs differ by orders of magnitude: XGBoost trains
in 3–5 s and predicts a basin-day in 0.18–0.27 ms on one CPU thread, against 4–25 min of GPU training and 21–43 ms
per prediction for the recurrent networks. At equal accuracy, the cheapest model is therefore the rational
operational choice, provided that the persistence baseline is reported and the underestimation of flood peaks
is addressed. This version corrects an earlier analysis in which only the tree models received past streamflow,
and that input leaked future values.

**Keywords:** flood forecasting; machine learning; deep learning; computational cost; persistence baseline;
Caravan.

**JEL codes:** C45, C53, Q54, Q25.

## Resumen

Las organizaciones que operan servicios de pronóstico de inundaciones deben elegir entre modelos que difieren en
precisión y en el costo de entrenarlos y ejecutarlos. Comparamos dos ensambles de árboles (Random Forest, XGBoost)
y tres redes neuronales recurrentes (GRU, LSTM y una LSTM con incrustación de atributos estáticos, ME-LSTM) para
pronosticar el caudal diario con un día de anticipación, usando el conjunto de datos Caravan. Todos los modelos
usan las mismas entradas, las mismas 30 cuencas de entrenamiento y los mismos días de evaluación. Cada modelo se
ejecuta solo con forzamiento meteorológico y con forzamiento más el caudal observado el día anterior. Los modelos
se evalúan en 1.000 cuencas no usadas en el entrenamiento, elegidas al azar, y se comparan con dos referencias:
persistencia (mañana igual a hoy) y climatología por día del año. Los modelos que solo usan forzamiento alcanzan
una eficiencia de Nash–Sutcliffe (NSE) mediana de 0,338–0,402, por debajo de la persistencia (0,682). Con el caudal
previo, los cinco modelos alcanzan una NSE mediana de 0,759–0,775 y superan a la persistencia en el 66–73% de las
cuencas evaluadas. Ninguna familia de modelos domina: la diferencia entre ellas es menor que la variación entre
semillas de una sola red neuronal. La persistencia sigue siendo mejor en la eficiencia de Kling–Gupta (0,840
frente a 0,764–0,798) y en el volumen del 2% de caudales más altos, que todos los modelos subestiman en un 22–30%.
Los costos difieren en órdenes de magnitud: XGBoost se entrena en 3–5 s y pronostica una cuenca-día en
0,18–0,27 ms con un solo hilo de CPU, frente a 4–25 min de entrenamiento en GPU y 21–43 ms por pronóstico de las
redes recurrentes. Con precisión equivalente, el modelo más barato es la elección operativa racional, siempre que
se informe la referencia de persistencia y se atienda la subestimación de los picos. Esta versión corrige un
análisis anterior en el que solo los modelos de árboles recibían el caudal previo, y esa entrada filtraba
valores futuros.

**Palabras clave:** pronóstico de inundaciones; aprendizaje automático; aprendizaje profundo; costo computacional;
referencia de persistencia; Caravan.

---

## 1. Introduction

A public agency, utility or insurer that operates a flood-forecasting service makes a resource-allocation
decision. More complex models may promise higher accuracy, but they also need specialised hardware, longer
training and retraining cycles, and scarcer staff skills, as in other technology-adoption decisions where cost and performance must be weighed together (Jain, 2026). The decision is sound only if two things are known: how
much accuracy each model adds over the cheapest credible alternative, and what that accuracy costs.

Published comparisons of machine-learning (ML) and deep-learning (DL) models for streamflow forecasting often
leave both unclear. Models are fed different inputs or trained on different data. Results are rarely compared
with a naive forecast. Computational cost is reported, if at all, under conditions that are not comparable
between models.

This paper makes three contributions:

1. **An equal-input comparison.** Five models (two tree ensembles and three recurrent networks) receive identical
   inputs, identical training basins and identical evaluation days. The role of past streamflow is isolated by
   running every model with and without it.
2. **A persistence reference.** Every result is reported against persistence and climatology baselines,
   including the metrics on which persistence wins.
3. **A reproducible cost measurement.** Training time, single-thread inference latency and model size are
   measured under one protocol, so that accuracy and cost can be read together.

**Correction of an earlier analysis.** A previous version of this study reported that XGBoost outperformed the
recurrent networks by a wide margin (median NSE ≈ 0.80 vs ≈ 0.35). An audit of the code showed that this
comparison was not fair:
- only the tree models received lagged streamflow;
- missing streamflow values were filled by interpolation, which leaked future observations into that input;
- the model families were trained on different basins and scored on different days;
- a configuration-file encoding error silently changed the tree-model settings.

All of these issues are corrected here (Section 2.6), and the earlier headline result does not survive the
correction.

## 2. Data and methods

### 2.1 Data
We use Caravan, a global collection of catchment data with daily meteorological forcing, streamflow and static
catchment attributes (Kratzert et al., 2023). After quality control, 4,841 basins remain.
A basin is excluded if:
- more than 5% of its streamflow values are missing in the study period; or
- it has fewer than 365 observed training days; or
- it has fewer than 30 observed test days.

The periods are:
- training: 1980-10-01 to 2000-09-30;
- validation (early stopping only): 2000-10-01 to 2005-09-30;
- test: 2005-10-01 to 2014-09-30.

Forcing and streamflow are standardised per basin with training-period statistics only. Static attributes are
standardised across basins.

### 2.2 Forecasting task and inputs
The target is the observed streamflow on day *t*. All models receive the same seven daily forcing variables up
to and including day *t*, plus the same static catchment attributes. Each model is run in two variants:
- **forcing only**;
- **+ past Q**, which adds observed streamflow up to day *t*−1. This matches operational use, where yesterday's
  gauge reading is available.

Gaps of up to three days in the inputs are filled forward in time only, and a missing-value flag is supplied.
Targets are never filled.

### 2.3 Models
- **Tree ensembles:** Random Forest (100 trees) and XGBoost (up to 500 boosting rounds, early stopping on the
  validation period). Inputs: same-day forcing, forcing lags of 1, 2, 3, 7, 14 and 30 days, and rolling means and
  standard deviations over 7, 14 and 30 days. The + past Q variant adds streamflow lags of 1, 2, 3, 7, 14 and
  30 days, all ending at *t*−1.
- **Recurrent networks:** GRU, LSTM and ME-LSTM (an LSTM whose output is combined with a learned embedding of the
  static attributes). Each reads a 365-day input window ending on day *t*.
  - Training: mean-squared-error loss, mixed precision, up to 50 epochs.
  - Early stopping: patience 5, on the median per-basin validation NSE.
  - Seeds: each network is trained with three random seeds (42, 43, 44); the seed range is reported.
  - The tree models were trained once (seed 42).

### 2.4 Training and evaluation design
All models are trained on the same 30 basins, drawn at random (seed 42) from the 4,841. Evaluation uses all 30
training basins and a random sample (seed 42) of 1,000 of the 4,811 held-out basins; the sample was fixed before
scoring. In each basin, every model and baseline is scored on the same set of test days. These are days with a
complete 365-day forcing window, an observed target and an available previous-day streamflow. The median basin
has 3,287 evaluation days (range 2,800–3,287), and 1,026 of the 1,030 scored basins start evaluation on
2005-10-01.

**Baselines:**
- **Persistence:** the forecast for day *t* equals the observed streamflow on day *t*−1.
- **Climatology:** the training-period mean for the same day of the year.

### 2.5 Metrics
- **NSE:** Nash–Sutcliffe efficiency (Nash & Sutcliffe, 1970).
- **KGE:** Kling–Gupta efficiency in its 2009 form (Gupta et al., 2009). The 2012 variant (Kling et al.,
  2012) is reported in the supplementary tables.
- **PBIAS-HF:** percent bias of the predicted volume on days whose observed flow is above the basin's 98th
  percentile, i.e. the top 2% of flows. Negative values mean underestimation.
- **MPTE:** mean peak-timing error in days, following the NeuralHydrology definition (Kratzert et al., 2022).
  Observed peaks at least 100 days apart are matched to the largest prediction within ±3 days. By construction,
  persistence has an MPTE of exactly one day.

Scores are computed per basin and summarised by the median across basins. We also report the share of basins in
which a model's NSE exceeds that of persistence.

### 2.6 Corrections relative to the earlier version
1. Streamflow inputs are no longer interpolated across gaps, which had leaked future values into lagged
   streamflow.
2. Lags are defined by calendar date, not by row position.
3. All models use identical inputs and training basins.
4. All models are scored on a common set of days.
5. A file-encoding error in the configuration had caused the Random Forest to use 500 trees and XGBoost a
   1,000-round cap instead of the stated 100 and 500. The stated settings are now enforced.
6. The figure plotting high-flow bias no longer inverts its sign.
7. The basin count is corrected to 4,841.
8. The peak-timing metric now follows the NeuralHydrology definition. Values from the earlier version are not
   comparable and are not used.

### 2.7 Cost measurement
- **Training time:** model fitting only. Random Forest ran on all CPU cores; XGBoost and the recurrent networks
  ran on the GPU.
- **Inference latency:** one CPU thread, with operating-system power throttling disabled; median of three
  separate processes, each with 100 timed repetitions after 5 warm-up runs. We report latency for one basin-day
  and for a batch of 64.
- **Memory:** model size on disk and the memory added by loading the model.
- **Hardware:** AMD Ryzen 7 7445HS, 31.3 GB RAM, NVIDIA GeForce RTX 4050 Laptop GPU.

All code, configurations and results tables are in the project repository.

## 3. Results

### 3.1 Skill against the baselines

**Table 1.** Test-period skill on 1,000 held-out basins (medians across basins). Recurrent networks: mean of three
seed medians, with the seed range in brackets.

| Model | Inputs | NSE | KGE | PBIAS-HF (%) | MPTE (days) | Share of basins with NSE above persistence |
|---|---|---|---|---|---|---|
| Persistence | baseline | 0.682 | 0.840 | −15.1 | 1.000 | – |
| Climatology | baseline | 0.072 | 0.082 | −79.3 | 1.700 | 0.066 |
| Random Forest | forcing only | 0.390 | 0.387 | −58.3 | 0.789 | 0.264 |
| XGBoost | forcing only | 0.402 | 0.448 | −51.0 | 0.786 | 0.277 |
| GRU | forcing only | 0.394 [0.385–0.399] | 0.463 | −48.7 | 0.828 | 0.281 |
| LSTM | forcing only | 0.338 [0.327–0.347] | 0.440 | −48.9 | 0.853 | 0.243 |
| ME-LSTM | forcing only | 0.372 [0.367–0.375] | 0.444 | −50.9 | 0.830 | 0.272 |
| Random Forest | + past Q | 0.772 | 0.764 | −30.0 | 0.950 | 0.725 |
| XGBoost | + past Q | 0.760 | 0.784 | −26.1 | 0.857 | 0.656 |
| GRU | + past Q | 0.775 [0.770–0.778] | 0.794 | −24.4 | 0.823 | 0.722 |
| LSTM | + past Q | 0.759 [0.721–0.779] | 0.795 | −23.0 | 0.857 | 0.687 |
| ME-LSTM | + past Q | 0.762 [0.756–0.772] | 0.798 | −22.2 | 0.847 | 0.718 |

**Forcing-only models.** Without streamflow input, every model scores below persistence. Median NSE is
0.338–0.402 against 0.682 for persistence, and each model beats persistence in only 24–28% of basins. All of
them clearly outperform climatology (NSE 0.072).

**Models with past Q.** Adding the previous day's streamflow raises median NSE to 0.759–0.775 for all five
models. Each then beats persistence in 66–73% of held-out basins.

**Where persistence still wins.** The NSE gain does not extend to every criterion:
- **KGE:** persistence 0.840 against 0.764–0.798 for the models.
- **Top 2% of flows:** all models underestimate the volume by 22.2–30.0% with past Q and by 48.7–58.3% without
  it, compared with 15.1% for persistence.
- **Peak timing:** the models are slightly better (0.82–0.95 days against 1.00 day).

The models therefore improve average squared error but are less faithful than persistence to flood-peak volumes.

### 3.2 Equal inputs remove the gap between model families
With identical inputs, no family dominates.
- **With past Q:** Random Forest 0.772, GRU 0.775, ME-LSTM 0.762, XGBoost 0.760, LSTM 0.759. The whole spread
  (0.016) is smaller than the seed range of the LSTM alone (0.721–0.779).
- **Forcing only:** the spread is 0.338–0.402.

The large advantage of XGBoost reported in the earlier version therefore came from unequal inputs, not from the
algorithm.

### 3.3 Why the recurrent networks are indistinguishable
A diagnostic analysis rules out an implementation error and a degenerate solution:
- The networks' predictions correlate strongly with one another (median r = 0.944–0.980).
- They respond to precipitation: permuting it in time lowers NSE by 0.35–0.48.
- Their output keeps 70–78% of the observed standard deviation.

With identical inputs and 30 training basins, the three architectures converge to nearly the same
rainfall–runoff mapping. The gap between validation and test scores is spatial. On the training basins, test NSE
(0.573–0.588 for the earlier networks) matches validation NSE (0.573–0.580). It drops only on basins not seen in
training. Past streamflow narrows this gap: training basins score 0.776–0.800 and held-out basins 0.759–0.775.

### 3.4 Computational cost

**Table 2.** Training and inference cost (inference on one CPU thread; latency is the median of three processes,
with the across-process range in brackets).

| Model | Inputs | Mean training time (s) | Device | Latency, 1 basin-day (ms) | Latency, batch of 64 (ms) | Model file (MB) |
|---|---|---|---|---|---|---|
| Random Forest | + past Q | 64.3 | CPU | 3.28 [3.20–7.01] | 8.50 [8.09–8.74] | 37.57 |
| XGBoost | + past Q | 3.2 | GPU | 0.18 [0.18–0.26] | 0.60 [0.60–1.09] | 1.31 |
| GRU | + past Q | 648.9 | GPU | 42.87 [40.80–43.32] | 618.86 [616.41–629.08] | 2.32 |
| LSTM | + past Q | 743.4 | GPU | 20.66 [20.02–21.25] | 543.55 [542.14–548.17] | 3.09 |
| ME-LSTM | + past Q | 889.4 | GPU | 20.84 [20.78–22.95] | 561.67 [560.01–562.21] | 3.18 |

The forcing-only variants have similar costs; full values are in the supplementary material.

At statistically indistinguishable accuracy, XGBoost costs far less than the recurrent networks:
- **Training:** 3.2 s against 648.9–889.4 s on average, about two orders of magnitude.
- **Inference:** two orders of magnitude faster per prediction.
- **Size:** the smallest model file.

Random Forest trains without a GPU but produces the largest model files.

## 4. Discussion: what the trade-off means for an operator

For a daily forecasting cycle, every model's inference time is negligible. Latency does not separate the
options. The costs that do matter are:
- the hardware needed for training (a GPU for the recurrent networks);
- the time needed to retrain when new data arrive or the gauge network changes;
- the specialist skills needed to maintain the system.

On all three, gradient-boosted trees are the cheapest option among models with equal skill. An operator can
therefore choose XGBoost without sacrificing accuracy at this data scale.

Two findings qualify this recommendation.
1. **Persistence is a demanding baseline.** A model that does not use the latest streamflow observation is worse
   than simply repeating it. Any claim of forecasting value should therefore be stated relative to persistence.
2. **All learned models underestimate flood peaks.** They miss 22–30% of the volume of the highest 2% of flows,
   more than persistence does. For flood warning, where the cost of a missed peak is far larger than that of an
   average error, this is the most important weakness. It suggests that loss functions or post-processing aimed
   at high flows should precede any operational use.

## 5. Limitations
- **Training budget:** all models were trained on 30 basins. Larger training sets, where the recurrent networks
  are often reported to gain the most, were not tested. The ranking may change with more data.
- **Single runs for the tree models:** Random Forest and XGBoost were trained once. Their seed-to-seed variability
  is unknown, so the small differences among the + past Q models cannot be turned into a ranking.
- **Sampled evaluation:** held-out results use a random sample of 1,000 of the 4,811 held-out basins, fixed before
  scoring, rather than all basins.
- **Single forecasting task:** we studied one-day-ahead forecasts with observed (not forecast) meteorological
  inputs. Longer lead times and real-time weather forecasts are outside this study.
- **Single hardware platform:** costs were measured on one laptop. Absolute times will differ on other hardware;
  the relative ordering is the result of interest.

## 6. Conclusion
When five ML and DL models receive identical inputs and data, their accuracy for one-day-ahead streamflow
forecasting is practically the same: median held-out NSE is 0.759–0.775 with past streamflow. Their costs differ
by orders of magnitude. All of them improve on persistence in NSE but not in KGE or flood-peak volume, and all
underestimate the largest flows. For an organisation choosing a forecasting model, the evidence favours the
cheapest adequate model (here, XGBoost), together with routine comparison against persistence and specific
attention to flood peaks. An earlier version of this analysis overstated the advantage of tree models because
of unequal inputs and data leakage; this version corrects it.

## Data and code availability
Caravan is openly available (Kratzert et al., 2023). Code, configuration files, the list of training and
evaluation basins, and all result tables are in the project repository [REF: repository URL].

## References

[Keep every entry of the original manuscript's reference list unchanged, and add the five entries below in
alphabetical order.]

Gupta, H. V., Kling, H., Yilmaz, K. K., & Martinez, G. F. (2009). Decomposition of the mean squared error and NSE
performance criteria: Implications for improving hydrological modelling. *Journal of Hydrology, 377*(1–2), 80–91.
https://doi.org/10.1016/j.jhydrol.2009.08.003

Kling, H., Fuchs, M., & Paulin, M. (2012). Runoff conditions in the upper Danube basin under an ensemble of
climate change scenarios. *Journal of Hydrology, 424–425*, 264–277. https://doi.org/10.1016/j.jhydrol.2012.01.011

Kratzert, F., Gauch, M., Nearing, G., & Klotz, D. (2022). NeuralHydrology — A Python library for deep learning
research in hydrology. *Journal of Open Source Software, 7*(71), 4050. https://doi.org/10.21105/joss.04050

Nash, J. E., & Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I — A discussion of
principles. *Journal of Hydrology, 10*(3), 282–290. https://doi.org/10.1016/0022-1694(70)90255-6

[Kratzert et al. (2023), Caravan, and Jain (2026) are already in the original list.]
