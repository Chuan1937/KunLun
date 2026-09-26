# AWRPSI experiment log

Dataset: 54009 windows, 639 raw features, 192 positive windows on 8 boilers.

All figures are leave-one-device-out (LODO) out-of-fold. The held-out boiler
contributes neither rows nor its feature selection to the scoring model.

Score is the organiser's `100 * min(1, Recall * exp(3 * (tau - FPR)))`; the
statement does not publish `tau`, so `score_worst` is the minimum over
tau in {0.01, 0.02, 0.03, 0.05, 0.10} and is the number to trust.

## gbm / top_k=60

Wall clock: 30s

```
===== gbm / top_k=60 =====
pooled AUC                   : 0.5820
positives / negatives        : 192 / 53817
chosen threshold             : 0.886295 (flags 4181, recall 0.240, FPR 0.0768)
score at that threshold      : worst-tau 19.61 | mean-tau 21.68
     score_tau0.01 : 19.61
     score_tau0.02 : 20.20
     score_tau0.03 : 20.82
     score_tau0.05 : 22.11
      score_tau0.1 : 25.68
FPR-budget frontier:
    budget<=0.01 thr=0.9774 n= 480 recall=0.026 fpr=0.0088 worst=2.61
    budget<=0.02 thr=0.9774 n= 480 recall=0.026 fpr=0.0088 worst=2.61
    budget<=0.03 thr=0.9433 n=1619 recall=0.047 fpr=0.0299 worst=4.42
    budget<=0.05 thr=0.9172 n=2698 recall=0.141 fpr=0.0496 worst=12.49
    budget<=0.08 thr=0.8863 n=4181 recall=0.240 fpr=0.0768 worst=19.61
best rows of the threshold curve:
    thr=0.79292 n=9443 recall=0.438 fpr=0.1739 worst=26.76 mean=29.59
    thr=0.79291 n=9444 recall=0.438 fpr=0.1739 worst=26.76 mean=29.59
    thr=0.79290 n=9445 recall=0.438 fpr=0.1739 worst=26.75 mean=29.59
    thr=0.79290 n=9446 recall=0.438 fpr=0.1740 worst=26.75 mean=29.59
    thr=0.79289 n=9447 recall=0.438 fpr=0.1740 worst=26.75 mean=29.58
    thr=0.79289 n=9448 recall=0.438 fpr=0.1740 worst=26.75 mean=29.58
    thr=0.79289 n=9449 recall=0.438 fpr=0.1740 worst=26.75 mean=29.58
    thr=0.79287 n=9450 recall=0.438 fpr=0.1740 worst=26.75 mean=29.58
    thr=0.79285 n=9451 recall=0.438 fpr=0.1741 worst=26.74 mean=29.58
    thr=0.79281 n=9452 recall=0.438 fpr=0.1741 worst=26.74 mean=29.58
```

## logreg / top_k=60

Wall clock: 38s

```
===== logreg / top_k=60 =====
pooled AUC                   : 0.6619
positives / negatives        : 192 / 53817
chosen threshold             : 0.883886 (flags 4345, recall 0.365, FPR 0.0794)
score at that threshold      : worst-tau 29.60 | mean-tau 32.74
     score_tau0.01 : 29.60
     score_tau0.02 : 30.50
     score_tau0.03 : 31.43
     score_tau0.05 : 33.38
      score_tau0.1 : 38.78
FPR-budget frontier:
    budget<=0.01 thr=0.9682 n= 540 recall=0.109 fpr=0.0096 worst=10.95
    budget<=0.02 thr=0.9514 n= 992 recall=0.146 fpr=0.0179 worst=14.24
    budget<=0.03 thr=0.9340 n=1580 recall=0.188 fpr=0.0287 worst=17.73
    budget<=0.05 thr=0.9136 n=2561 recall=0.250 fpr=0.0467 worst=22.39
    budget<=0.08 thr=0.8839 n=4345 recall=0.365 fpr=0.0794 worst=29.60
best rows of the threshold curve:
    thr=0.87268 n=5218 recall=0.406 fpr=0.0955 worst=31.43 mean=34.76
    thr=0.87266 n=5219 recall=0.406 fpr=0.0955 worst=31.43 mean=34.76
    thr=0.87264 n=5220 recall=0.406 fpr=0.0955 worst=31.43 mean=34.76
    thr=0.87261 n=5221 recall=0.406 fpr=0.0956 worst=31.43 mean=34.76
    thr=0.87261 n=5222 recall=0.406 fpr=0.0956 worst=31.43 mean=34.76
    thr=0.87259 n=5223 recall=0.406 fpr=0.0956 worst=31.42 mean=34.75
    thr=0.87257 n=5224 recall=0.406 fpr=0.0956 worst=31.42 mean=34.75
    thr=0.87256 n=5225 recall=0.406 fpr=0.0956 worst=31.42 mean=34.75
    thr=0.87256 n=5226 recall=0.406 fpr=0.0957 worst=31.42 mean=34.75
    thr=0.87253 n=5227 recall=0.406 fpr=0.0957 worst=31.42 mean=34.75
```

## gbm+logreg / top_k=60

Wall clock: 43s

```
===== gbm+logreg / top_k=60 =====
pooled AUC                   : 0.6312
positives / negatives        : 192 / 53817
chosen threshold             : 0.842169 (flags 4187, recall 0.354, FPR 0.0765)
score at that threshold      : worst-tau 29.01 | mean-tau 32.08
     score_tau0.01 : 29.01
     score_tau0.02 : 29.89
     score_tau0.03 : 30.80
     score_tau0.05 : 32.71
      score_tau0.1 : 38.00
FPR-budget frontier:
    budget<=0.01 thr=0.9470 n= 494 recall=0.031 fpr=0.0091 worst=3.13
    budget<=0.02 thr=0.9173 n=1107 recall=0.167 fpr=0.0200 worst=16.18
    budget<=0.03 thr=0.9089 n=1364 recall=0.229 fpr=0.0245 worst=21.94
    budget<=0.05 thr=0.8761 n=2556 recall=0.255 fpr=0.0466 worst=22.87
    budget<=0.08 thr=0.8422 n=4187 recall=0.354 fpr=0.0765 worst=29.01
best rows of the threshold curve:
    thr=0.78697 n=7082 recall=0.427 fpr=0.1301 worst=29.79 mean=32.95
    thr=0.78697 n=7083 recall=0.427 fpr=0.1301 worst=29.79 mean=32.94
    thr=0.78695 n=7084 recall=0.427 fpr=0.1301 worst=29.79 mean=32.94
    thr=0.78693 n=7085 recall=0.427 fpr=0.1301 worst=29.79 mean=32.94
    thr=0.78688 n=7086 recall=0.427 fpr=0.1301 worst=29.78 mean=32.94
    thr=0.78688 n=7087 recall=0.427 fpr=0.1302 worst=29.78 mean=32.94
    thr=0.78688 n=7088 recall=0.427 fpr=0.1302 worst=29.78 mean=32.94
    thr=0.78688 n=7089 recall=0.427 fpr=0.1302 worst=29.78 mean=32.93
    thr=0.78686 n=7090 recall=0.427 fpr=0.1302 worst=29.78 mean=32.93
    thr=0.78684 n=7091 recall=0.427 fpr=0.1302 worst=29.78 mean=32.93
```
