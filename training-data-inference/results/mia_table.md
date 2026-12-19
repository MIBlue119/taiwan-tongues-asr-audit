| set | prompt | score | N train / test | AUC | 95% CI | paired mean diff | frac train lower | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| zhtw | zh | raw::large-v2 | 1267 / 1267 | 0.490 | 0.470-0.510 | 0.0406 | 0.4878 | 0.22 |
| zhtw | zh | raw::ministry | 1267 / 1267 | 0.489 | 0.470-0.507 | 0.0412 | 0.498 | 0.53 |
| zhtw | zh | cal::ministry-large-v2 | 1267 / 1267 | 0.490 | 0.469-0.510 | 0.0006 | 0.4893 | 0.42 |
| hokkien | zh | raw::large-v2 | 604 / 302 | 0.481 | 0.459-0.518 | 0.0411 | 0.4437 | 0.28 |
| hokkien | zh | raw::ministry | 604 / 302 | 0.478 | 0.457-0.505 | 0.059 | 0.4735 | 0.13 |
| hokkien | zh | cal::ministry-large-v2 | 604 / 302 | 0.486 | 0.439-0.518 | 0.0179 | 0.4934 | 0.63 |
| hakka | zh | raw::large-v2 | 500 / 50 | 0.527 | 0.449-0.603 | -0.0275 | 0.56 | 0.44 |
| hakka | zh | raw::ministry | 500 / 50 | 0.516 | 0.435-0.598 | -0.0343 | 0.54 | 0.61 |
| hakka | zh | cal::ministry-large-v2 | 500 / 50 | 0.510 | 0.412-0.596 | -0.0068 | 0.5 | 0.95 |
| en | zh | raw::large-v2 | 801 / 267 | 0.534 | 0.493-0.573 | -0.071 | 0.4831 | 0.96 |
| en | zh | raw::ministry | 801 / 267 | 0.519 | 0.479-0.559 | -0.0632 | 0.4644 | 0.96 |
| en | zh | cal::ministry-large-v2 | 801 / 267 | 0.500 | 0.460-0.540 | 0.0078 | 0.4419 | 0.37 |
| en | en | raw::large-v2 | 801 / 267 | 0.517 | 0.478-0.557 | -0.0419 | 0.4457 | 0.37 |
| en | en | raw::ministry | 801 / 267 | 0.523 | 0.484-0.561 | -0.0783 | 0.4719 | 0.98 |
| en | en | cal::ministry-large-v2 | 801 / 267 | 0.517 | 0.478-0.558 | -0.0364 | 0.4644 | 0.93 |
| hakka_norm | zh | raw::large-v2 | 500 / 50 | 0.551 | 0.462-0.633 | -0.0726 | 0.56 | 0.3 |
| hakka_norm | zh | raw::ministry | 500 / 50 | 0.507 | 0.428-0.588 | -0.0301 | 0.46 | 0.96 |
| hakka_norm | zh | cal::ministry-large-v2 | 500 / 50 | 0.460 | 0.369-0.554 | 0.0425 | 0.46 | 0.32 |
| en_norm | zh | raw::large-v2 | 801 / 267 | 0.504 | 0.465-0.543 | -0.0201 | 0.4494 | 0.092 |
| en_norm | zh | raw::ministry | 801 / 267 | 0.498 | 0.459-0.540 | -0.0114 | 0.3895 | 0.033 |
| en_norm | zh | cal::ministry-large-v2 | 801 / 267 | 0.506 | 0.466-0.547 | 0.0087 | 0.4981 | 0.78 |
| zhtw_other | zh | raw::large-v2 | 800 / 800 | 0.529 | 0.501-0.555 | -0.0366 | 0.5238 | 0.066 |
| zhtw_other | zh | raw::ministry | 800 / 800 | 0.504 | 0.477-0.531 | -0.0174 | 0.515 | 0.41 |
| zhtw_other | zh | cal::ministry-large-v2 | 800 / 800 | 0.484 | 0.457-0.511 | 0.0193 | 0.4913 | 0.44 |
| hokkien_other | zh | raw::large-v2 | 500 / 500 | 0.511 | 0.480-0.539 | -0.0213 | 0.478 | 0.85 |
| hokkien_other | zh | raw::ministry | 500 / 500 | 0.508 | 0.474-0.542 | 0.0004 | 0.514 | 0.97 |
| hokkien_other | zh | cal::ministry-large-v2 | 500 / 500 | 0.487 | 0.447-0.526 | 0.0217 | 0.52 | 0.76 |
| zhtw | control: train-vs-test design, POSITIVE | zh | raw::small | 633 / 633 | 0.470 | 0.444-0.496 | 0.0632 | 0.485 | 0.27 |
| zhtw | control: train-vs-test design, POSITIVE | zh | raw::small-ep1 | 633 / 633 | 0.658 | 0.631-0.682 | -0.1427 | 0.6588 | 1.7e-23 |
| zhtw | control: train-vs-test design, POSITIVE | zh | raw::small-ep2 | 633 / 633 | 0.767 | 0.744-0.792 | -0.201 | 0.7788 | 6.6e-59 |
| zhtw | control: train-vs-test design, POSITIVE | zh | raw::small-ep4 | 633 / 633 | 0.862 | 0.840-0.881 | -0.2231 | 0.8657 | 1.6e-88 |
| zhtw | control: train-vs-test design, POSITIVE | zh | cal::small-ep1-small | 633 / 633 | 0.658 | 0.631-0.686 | -0.2059 | 0.6382 | 2.4e-17 |
| zhtw | control: train-vs-test design, POSITIVE | zh | cal::small-ep2-small | 633 / 633 | 0.689 | 0.661-0.715 | -0.2642 | 0.6809 | 2.6e-23 |
| zhtw | control: train-vs-test design, POSITIVE | zh | cal::small-ep4-small | 633 / 633 | 0.692 | 0.666-0.718 | -0.2862 | 0.6904 | 5.1e-25 |
| zhtw | control: train-vs-test design, NEGATIVE | zh | raw::small | 634 / 634 | 0.494 | 0.468-0.522 | 0.0346 | 0.4984 | 0.89 |
| zhtw | control: train-vs-test design, NEGATIVE | zh | raw::small-ep1 | 634 / 634 | 0.516 | 0.489-0.541 | -0.0115 | 0.5284 | 0.28 |
| zhtw | control: train-vs-test design, NEGATIVE | zh | raw::small-ep2 | 634 / 634 | 0.505 | 0.476-0.535 | -0.0055 | 0.5063 | 0.74 |
| zhtw | control: train-vs-test design, NEGATIVE | zh | raw::small-ep4 | 634 / 634 | 0.502 | 0.473-0.529 | 0.0041 | 0.511 | 0.68 |
| zhtw | control: train-vs-test design, NEGATIVE | zh | cal::small-ep1-small | 634 / 634 | 0.518 | 0.490-0.545 | -0.046 | 0.5126 | 0.36 |
| zhtw | control: train-vs-test design, NEGATIVE | zh | cal::small-ep2-small | 634 / 634 | 0.506 | 0.479-0.534 | -0.04 | 0.5016 | 0.64 |
| zhtw | control: train-vs-test design, NEGATIVE | zh | cal::small-ep4-small | 634 / 634 | 0.505 | 0.478-0.535 | -0.0305 | 0.5 | 0.87 |
| zhtw | control: train-vs-other design, POSITIVE | zh | raw::small | 400 / 400 | 0.529 | 0.495-0.563 | -0.0336 | 0.53 | 0.32 |
| zhtw | control: train-vs-other design, POSITIVE | zh | raw::small-ep1 | 400 / 400 | 0.692 | 0.654-0.730 | -0.2209 | 0.7225 | 3e-22 |
| zhtw | control: train-vs-other design, POSITIVE | zh | raw::small-ep2 | 400 / 400 | 0.782 | 0.749-0.813 | -0.2754 | 0.785 | 1.8e-39 |
| zhtw | control: train-vs-other design, POSITIVE | zh | raw::small-ep4 | 400 / 400 | 0.866 | 0.842-0.890 | -0.3129 | 0.8875 | 4.2e-58 |
| zhtw | control: train-vs-other design, POSITIVE | zh | cal::small-ep1-small | 400 / 400 | 0.644 | 0.612-0.675 | -0.1872 | 0.66 | 6.2e-11 |
| zhtw | control: train-vs-other design, POSITIVE | zh | cal::small-ep2-small | 400 / 400 | 0.658 | 0.627-0.687 | -0.2418 | 0.6725 | 3.8e-13 |
| zhtw | control: train-vs-other design, POSITIVE | zh | cal::small-ep4-small | 400 / 400 | 0.661 | 0.630-0.693 | -0.2793 | 0.6775 | 5.9e-14 |
| zhtw | control: train-vs-other design, NEGATIVE | zh | raw::small | 400 / 400 | 0.494 | 0.459-0.529 | -0.0466 | 0.485 | 0.88 |
| zhtw | control: train-vs-other design, NEGATIVE | zh | raw::small-ep1 | 400 / 400 | 0.485 | 0.445-0.524 | -0.025 | 0.485 | 0.77 |
| zhtw | control: train-vs-other design, NEGATIVE | zh | raw::small-ep2 | 400 / 400 | 0.507 | 0.469-0.541 | -0.0657 | 0.505 | 0.24 |
| zhtw | control: train-vs-other design, NEGATIVE | zh | raw::small-ep4 | 400 / 400 | 0.487 | 0.450-0.522 | -0.0551 | 0.475 | 0.55 |
| zhtw | control: train-vs-other design, NEGATIVE | zh | cal::small-ep1-small | 400 / 400 | 0.508 | 0.469-0.546 | 0.0217 | 0.505 | 0.62 |
| zhtw | control: train-vs-other design, NEGATIVE | zh | cal::small-ep2-small | 400 / 400 | 0.538 | 0.502-0.572 | -0.0191 | 0.5425 | 0.076 |
| zhtw | control: train-vs-other design, NEGATIVE | zh | cal::small-ep4-small | 400 / 400 | 0.526 | 0.486-0.566 | -0.0084 | 0.535 | 0.2 |

Level of the calibrated score (NLL_target - NLL_reference, nats per token; negative = target fits better than its base)

| set | score | group | N | mean | median | share negative | N (refs without punctuation) | median | share negative |
|---|---|---|---|---|---|---|---|---|---|
| zhtw (zh) | cal::ministry-large-v2 | train | 1267 | 0.1215 | -0.011 | 0.5193 | 1181 | -0.0209 | 0.5529 |
| zhtw (zh) | cal::ministry-large-v2 | test | 1267 | 0.121 | -0.0155 | 0.5272 | 1198 | -0.0253 | 0.5551 |
| hokkien (zh) | cal::ministry-large-v2 | train | 604 | 1.6419 | 1.6578 | 0.0 |  |  |  |
| hokkien (zh) | cal::ministry-large-v2 | test | 302 | 1.624 | 1.6133 | 0.0033 |  |  |  |
| hakka (zh) | cal::ministry-large-v2 | train | 500 | 0.227 | 0.258 | 0.288 |  |  |  |
| hakka (zh) | cal::ministry-large-v2 | test | 50 | 0.2338 | 0.2851 | 0.28 |  |  |  |
| en (zh) | cal::ministry-large-v2 | train | 801 | 1.5461 | 1.4679 | 0.01 | 18 | 0.1021 | 0.3889 |
| en (zh) | cal::ministry-large-v2 | test | 267 | 1.5382 | 1.4591 | 0.0187 | 7 | -0.2254 | 0.5714 |
| en (en) | cal::ministry-large-v2 | train | 801 | 0.3939 | 0.3046 | 0.2659 | 18 | -1.4511 | 0.8889 |
| en (en) | cal::ministry-large-v2 | test | 267 | 0.4303 | 0.3366 | 0.2734 | 7 | -1.0719 | 0.8571 |
| hakka_norm (zh) | cal::ministry-large-v2 | train | 500 | -0.4193 | -0.3972 | 0.796 |  |  |  |
| hakka_norm (zh) | cal::ministry-large-v2 | test | 50 | -0.4618 | -0.5299 | 0.82 |  |  |  |
| en_norm (zh) | cal::ministry-large-v2 | train | 801 | -0.6067 | -0.6402 | 0.9438 | 18 | -0.5406 | 0.7778 |
| en_norm (zh) | cal::ministry-large-v2 | test | 267 | -0.6154 | -0.6399 | 0.9326 | 7 | -0.8679 | 0.7143 |
| zhtw_other (zh) | cal::ministry-large-v2 | train | 800 | 0.1122 | -0.0058 | 0.5112 | 754 | -0.017 | 0.5424 |
| zhtw_other (zh) | cal::ministry-large-v2 | test | 800 | 0.0929 | -0.0151 | 0.5175 | 755 | -0.0254 | 0.5457 |
| hokkien_other (zh) | cal::ministry-large-v2 | train | 500 | 1.6158 | 1.6079 | 0.0 |  |  |  |
| hokkien_other (zh) | cal::ministry-large-v2 | test | 500 | 1.5941 | 1.6096 | 0.0 |  |  |  |
| zhtw | control: train-vs-test design, POSITIVE (zh) | cal::small-ep1-small | train | 633 | -0.4433 | -0.2092 | 0.9668 | 589 | -0.191 | 0.9643 |
| zhtw | control: train-vs-test design, POSITIVE (zh) | cal::small-ep1-small | test | 633 | -0.2374 | -0.0971 | 0.8215 | 595 | -0.0904 | 0.8118 |
| zhtw | control: train-vs-test design, POSITIVE (zh) | cal::small-ep2-small | train | 633 | -0.5113 | -0.2535 | 0.9953 | 589 | -0.2337 | 0.9949 |
| zhtw | control: train-vs-test design, POSITIVE (zh) | cal::small-ep2-small | test | 633 | -0.2471 | -0.1106 | 0.8325 | 595 | -0.1005 | 0.8235 |
| zhtw | control: train-vs-test design, POSITIVE (zh) | cal::small-ep4-small | train | 633 | -0.5335 | -0.2727 | 1.0 | 589 | -0.2419 | 1.0 |
| zhtw | control: train-vs-test design, POSITIVE (zh) | cal::small-ep4-small | test | 633 | -0.2472 | -0.1192 | 0.8515 | 595 | -0.1127 | 0.842 |
| zhtw | control: train-vs-test design, NEGATIVE (zh) | cal::small-ep1-small | train | 634 | -0.2613 | -0.1059 | 0.8076 | 592 | -0.0985 | 0.8007 |
| zhtw | control: train-vs-test design, NEGATIVE (zh) | cal::small-ep1-small | test | 634 | -0.2153 | -0.0964 | 0.7839 | 603 | -0.0915 | 0.7745 |
| zhtw | control: train-vs-test design, NEGATIVE (zh) | cal::small-ep2-small | train | 634 | -0.2716 | -0.1176 | 0.817 | 592 | -0.1056 | 0.8091 |
| zhtw | control: train-vs-test design, NEGATIVE (zh) | cal::small-ep2-small | test | 634 | -0.2316 | -0.1138 | 0.8091 | 603 | -0.1064 | 0.8027 |
| zhtw | control: train-vs-test design, NEGATIVE (zh) | cal::small-ep4-small | train | 634 | -0.2668 | -0.1254 | 0.8202 | 592 | -0.1181 | 0.8142 |
| zhtw | control: train-vs-test design, NEGATIVE (zh) | cal::small-ep4-small | test | 634 | -0.2363 | -0.1263 | 0.8139 | 603 | -0.1131 | 0.8076 |
| zhtw | control: train-vs-other design, POSITIVE (zh) | cal::small-ep1-small | train | 400 | -0.4461 | -0.2177 | 0.9825 | 370 | -0.1913 | 0.9811 |
| zhtw | control: train-vs-other design, POSITIVE (zh) | cal::small-ep1-small | test | 400 | -0.2588 | -0.1121 | 0.7925 | 379 | -0.1056 | 0.781 |
| zhtw | control: train-vs-other design, POSITIVE (zh) | cal::small-ep2-small | train | 400 | -0.512 | -0.2449 | 0.995 | 370 | -0.2221 | 0.9973 |
| zhtw | control: train-vs-other design, POSITIVE (zh) | cal::small-ep2-small | test | 400 | -0.2702 | -0.1215 | 0.83 | 379 | -0.1074 | 0.8206 |
| zhtw | control: train-vs-other design, POSITIVE (zh) | cal::small-ep4-small | train | 400 | -0.541 | -0.2681 | 1.0 | 370 | -0.241 | 1.0 |
| zhtw | control: train-vs-other design, POSITIVE (zh) | cal::small-ep4-small | test | 400 | -0.2617 | -0.1275 | 0.81 | 379 | -0.1202 | 0.7995 |
| zhtw | control: train-vs-other design, NEGATIVE (zh) | cal::small-ep1-small | train | 400 | -0.2265 | -0.1165 | 0.7975 | 384 | -0.1071 | 0.7917 |
| zhtw | control: train-vs-other design, NEGATIVE (zh) | cal::small-ep1-small | test | 400 | -0.2482 | -0.1045 | 0.79 | 376 | -0.0968 | 0.7872 |
| zhtw | control: train-vs-other design, NEGATIVE (zh) | cal::small-ep2-small | train | 400 | -0.2679 | -0.1519 | 0.8475 | 384 | -0.1424 | 0.8438 |
| zhtw | control: train-vs-other design, NEGATIVE (zh) | cal::small-ep2-small | test | 400 | -0.2488 | -0.1154 | 0.82 | 376 | -0.1048 | 0.8191 |
| zhtw | control: train-vs-other design, NEGATIVE (zh) | cal::small-ep4-small | train | 400 | -0.2658 | -0.1524 | 0.8625 | 384 | -0.1447 | 0.8594 |
| zhtw | control: train-vs-other design, NEGATIVE (zh) | cal::small-ep4-small | test | 400 | -0.2574 | -0.1254 | 0.8425 | 376 | -0.1173 | 0.8404 |
