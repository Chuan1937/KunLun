# AWRPSI experiment log

Dataset: 54009 windows, 794 raw features, 192 positive windows on 8 boilers.

All figures are leave-one-device-out (LODO) out-of-fold. The held-out boiler
contributes neither rows nor its feature selection to the scoring model.

Score is the organiser's `100 * min(1, Recall * exp(3 * (tau - FPR)))`; the
statement does not publish `tau`, so `score_worst` is the minimum over
tau in {0.01, 0.02, 0.03, 0.05, 0.10} and is the number to trust.

## logreg / top_k=60

Wall clock: 40s

```
===== logreg / top_k=60 =====
pooled AUC                   : 0.6537
positives / negatives        : 192 / 53817
chosen threshold             : 0.881970 (flags 4108, recall 0.375, FPR 0.0750)
score at that threshold      : worst-tau 30.86 | mean-tau 34.13
     score_tau0.01 : 30.86
     score_tau0.02 : 31.80
     score_tau0.03 : 32.76
     score_tau0.05 : 34.79
      score_tau0.1 : 40.42
FPR-budget frontier:
    budget<=0.01 thr=0.9713 n= 498 recall=0.125 fpr=0.0088 worst=12.54
    budget<=0.02 thr=0.9507 n=1010 recall=0.161 fpr=0.0182 worst=15.75
    budget<=0.03 thr=0.9322 n=1614 recall=0.188 fpr=0.0293 worst=17.69
    budget<=0.05 thr=0.9069 n=2745 recall=0.297 fpr=0.0499 worst=26.33
    budget<=0.08 thr=0.8820 n=4108 recall=0.375 fpr=0.0750 worst=30.86
best rows of the threshold curve:
    thr=0.87517 n=4552 recall=0.391 fpr=0.0832 worst=31.36 mean=34.68
    thr=0.87517 n=4553 recall=0.391 fpr=0.0832 worst=31.36 mean=34.68
    thr=0.87515 n=4554 recall=0.391 fpr=0.0832 worst=31.36 mean=34.68
    thr=0.87515 n=4555 recall=0.391 fpr=0.0832 worst=31.36 mean=34.68
    thr=0.87510 n=4556 recall=0.391 fpr=0.0833 worst=31.35 mean=34.68
    thr=0.87508 n=4557 recall=0.391 fpr=0.0833 worst=31.35 mean=34.68
    thr=0.87505 n=4558 recall=0.391 fpr=0.0833 worst=31.35 mean=34.67
    thr=0.87500 n=4559 recall=0.391 fpr=0.0833 worst=31.35 mean=34.67
    thr=0.87504 n=4559 recall=0.391 fpr=0.0833 worst=31.35 mean=34.67
    thr=0.87498 n=4560 recall=0.391 fpr=0.0833 worst=31.35 mean=34.67
```

## gbm / top_k=60

Wall clock: 33s

```
===== gbm / top_k=60 =====
pooled AUC                   : 0.5955
positives / negatives        : 192 / 53817
chosen threshold             : 0.891264 (flags 3983, recall 0.203, FPR 0.0733)
score at that threshold      : worst-tau 16.80 | mean-tau 18.58
     score_tau0.01 : 16.80
     score_tau0.02 : 17.31
     score_tau0.03 : 17.84
     score_tau0.05 : 18.94
      score_tau0.1 : 22.01
FPR-budget frontier:
    budget<=0.01 thr=0.9785 n= 422 recall=0.026 fpr=0.0077 worst=2.62
    budget<=0.02 thr=0.9646 n= 845 recall=0.036 fpr=0.0156 worst=3.59
    budget<=0.03 thr=0.9452 n=1581 recall=0.052 fpr=0.0292 worst=4.92
    budget<=0.05 thr=0.9189 n=2686 recall=0.135 fpr=0.0494 worst=12.03
    budget<=0.08 thr=0.8913 n=3983 recall=0.203 fpr=0.0733 worst=16.80
best rows of the threshold curve:
    thr=0.78539 n=9797 recall=0.432 fpr=0.1805 worst=25.92 mean=28.67
    thr=0.78539 n=9798 recall=0.432 fpr=0.1805 worst=25.92 mean=28.66
    thr=0.78539 n=9799 recall=0.432 fpr=0.1805 worst=25.92 mean=28.66
    thr=0.78539 n=9800 recall=0.432 fpr=0.1806 worst=25.92 mean=28.66
    thr=0.78538 n=9801 recall=0.432 fpr=0.1806 worst=25.91 mean=28.66
    thr=0.78537 n=9802 recall=0.432 fpr=0.1806 worst=25.91 mean=28.66
    thr=0.78532 n=9803 recall=0.432 fpr=0.1806 worst=25.91 mean=28.66
    thr=0.78532 n=9804 recall=0.432 fpr=0.1806 worst=25.91 mean=28.66
    thr=0.78530 n=9805 recall=0.432 fpr=0.1806 worst=25.91 mean=28.65
    thr=0.78529 n=9806 recall=0.432 fpr=0.1807 worst=25.91 mean=28.65
```

## gbm+logreg / top_k=60

Wall clock: 45s

```
===== gbm+logreg / top_k=60 =====
pooled AUC                   : 0.6395
positives / negatives        : 192 / 53817
chosen threshold             : 0.840000 (flags 4254, recall 0.344, FPR 0.0778)
score at that threshold      : worst-tau 28.05 | mean-tau 31.02
     score_tau0.01 : 28.05
     score_tau0.02 : 28.90
     score_tau0.03 : 29.78
     score_tau0.05 : 31.62
      score_tau0.1 : 36.74
FPR-budget frontier:
    budget<=0.01 thr=0.9498 n= 419 recall=0.026 fpr=0.0077 worst=2.62
    budget<=0.02 thr=0.9202 n=1092 recall=0.089 fpr=0.0200 worst=8.59
    budget<=0.03 thr=0.9052 n=1593 recall=0.193 fpr=0.0289 worst=18.21
    budget<=0.05 thr=0.8786 n=2617 recall=0.240 fpr=0.0478 worst=21.39
    budget<=0.08 thr=0.8400 n=4254 recall=0.344 fpr=0.0778 worst=28.05
best rows of the threshold curve:
    thr=0.77090 n=7773 recall=0.448 fpr=0.1428 worst=30.07 mean=33.26
    thr=0.77090 n=7774 recall=0.448 fpr=0.1429 worst=30.07 mean=33.25
    thr=0.77086 n=7775 recall=0.448 fpr=0.1429 worst=30.07 mean=33.25
    thr=0.77083 n=7776 recall=0.448 fpr=0.1429 worst=30.06 mean=33.25
    thr=0.77082 n=7777 recall=0.448 fpr=0.1429 worst=30.06 mean=33.25
    thr=0.77075 n=7778 recall=0.448 fpr=0.1429 worst=30.06 mean=33.25
    thr=0.77075 n=7779 recall=0.448 fpr=0.1429 worst=30.06 mean=33.24
    thr=0.77074 n=7780 recall=0.448 fpr=0.1430 worst=30.06 mean=33.24
    thr=0.77070 n=7782 recall=0.448 fpr=0.1430 worst=30.05 mean=33.24
    thr=0.77065 n=7783 recall=0.448 fpr=0.1430 worst=30.05 mean=33.24
```
