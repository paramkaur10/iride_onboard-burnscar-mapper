# Paper preparation, second run (2026-11-30 01:32)

## Preflight

OK

```
{
 "windows": 24000,
 "keys": [
  "mask",
  "name",
  "refl",
  "teacher",
  "windows"
 ],
 "refl_dtype": "int16",
 "refl_shape": [
  1,
  7,
  256,
  256
 ],
 "teacher": "burnscar.pool.dequantise_logp",
 "teacher_mode": "logp",
 "class_freq": [
  0.6133,
  0.0,
  0.282,
  0.0615,
  0.0394,
  0.0038
 ],
 "class_weights": [
  0.701,
  10.0,
  1.033,
  2.213,
  2.766,
  8.912
 ],
 "gsd": {
  "min": 0.996,
  "max": 10.001,
  "share_2p5_to_2p9": 0.0875,
  "share_at_2p5": 0.000875
 },
 "sources": {
  "phisat2_sim": 12048,
  "heo": 11952
 },
 "median_reflectance": [
  0.1165,
  0.1146,
  0.1263,
  0.1473,
  0.1942,
  0.2223,
  0.2098
 ]
}
```

## Spread over the three trainings (test split)

| network | seeds | parameters (M) | IR (MB) | within 5 MB | latency (ms/tile) | HEO fresh IoU | HEO fresh IoU, scene mean | HEO burn IoU | HEO fresh IoU, worst resolution | PhiSat-2 (sim.) fresh IoU | Sentinel-2 fresh IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PyNAS F4 (flown) | 3 | 0.835 | 1.85 | yes | 46.5 | 0.548 ± 0.007 (0.541-0.555) | 0.584 ± 0.017 (0.569-0.602) | 0.432 ± 0.035 (0.399-0.469) | 0.515 ± 0.012 (0.505-0.528) | 0.882 ± 0.003 (0.879-0.885) | 0.680 ± 0.054 (0.620-0.722) |
| PyNAS F2 (rule pick of round 2) | 3 | 0.185 | 0.54 | yes | 38.7 | 0.493 ± 0.024 (0.465-0.508) | 0.537 ± 0.043 (0.487-0.564) | 0.415 ± 0.038 (0.388-0.459) | 0.475 ± 0.020 (0.453-0.493) | 0.875 ± 0.008 (0.869-0.883) | 0.849 ± 0.018 (0.829-0.863) |
| U-Net EfficientNet-B0 (full) | 3 | 5.820 | 12.05 | no | 97.9 | 0.525 ± 0.019 (0.508-0.546) | 0.543 ± 0.041 (0.501-0.582) | 0.422 ± 0.039 (0.378-0.453) | 0.499 ± 0.023 (0.473-0.514) | 0.879 ± 0.002 (0.878-0.881) | 0.789 ± 0.039 (0.751-0.829) |
| U-Net EfficientNet-B0, slim | 3 | 0.604 | 1.46 | yes | 73.0 | 0.520 ± 0.013 (0.510-0.535) | 0.533 ± 0.028 (0.513-0.565) | 0.413 ± 0.018 (0.395-0.431) | 0.501 ± 0.013 (0.493-0.516) | 0.878 ± 0.003 (0.874-0.880) | 0.740 ± 0.078 (0.650-0.794) |
| U-Net MobileNetV2, slim | 3 | 0.696 | 1.60 | yes | 45.0 | 0.409 ± 0.040 (0.384-0.455) | 0.469 ± 0.017 (0.453-0.487) | 0.331 ± 0.065 (0.285-0.406) | 0.401 ± 0.035 (0.379-0.442) | 0.873 ± 0.002 (0.871-0.874) | 0.592 ± 0.028 (0.571-0.625) |
| PyNAS F2, trained in FP32 | 3 | 0.185 | 0.54 | yes | 38.7 | 0.470 ± 0.020 (0.449-0.487) | 0.505 ± 0.018 (0.490-0.525) | 0.379 ± 0.034 (0.346-0.415) | 0.444 ± 0.016 (0.433-0.461) | 0.877 ± 0.004 (0.873-0.882) | 0.770 ± 0.110 (0.644-0.838) |
| PyNAS F2, without distillation | 3 | 0.185 | 0.54 | yes | 38.7 | 0.520 ± 0.008 (0.511-0.527) | 0.553 ± 0.015 (0.535-0.564) | 0.374 ± 0.039 (0.351-0.420) | 0.471 ± 0.015 (0.459-0.488) | 0.874 ± 0.002 (0.873-0.876) | 0.737 ± 0.092 (0.634-0.812) |
| PyNAS F1 | 3 | 1.148 | 2.48 | yes | 40.8 | 0.516 ± 0.016 (0.501-0.533) | 0.531 ± 0.023 (0.505-0.546) | 0.379 ± 0.038 (0.335-0.402) | 0.454 ± 0.040 (0.425-0.499) | 0.883 ± 0.003 (0.880-0.886) | 0.748 ± 0.040 (0.715-0.793) |
| PyNAS F3 | 3 | 1.313 | 2.78 | yes | 83.5 | 0.513 ± 0.014 (0.501-0.529) | 0.534 ± 0.021 (0.511-0.551) | 0.348 ± 0.008 (0.340-0.357) | 0.447 ± 0.018 (0.431-0.466) | 0.876 ± 0.003 (0.874-0.879) | 0.763 ± 0.056 (0.698-0.801) |
| PyNAS F5 | 3 | 0.184 | 0.53 | yes | 55.4 | 0.504 ± 0.008 (0.495-0.511) | 0.529 ± 0.012 (0.521-0.543) | 0.413 ± 0.043 (0.365-0.447) | 0.472 ± 0.023 (0.445-0.485) | 0.874 ± 0.008 (0.866-0.882) | 0.786 ± 0.069 (0.721-0.858) |
| PyNAS F6 | 3 | 0.586 | 1.29 | yes | 79.6 | 0.496 ± 0.029 (0.466-0.524) | 0.513 ± 0.039 (0.470-0.547) | 0.360 ± 0.055 (0.310-0.419) | 0.421 ± 0.033 (0.387-0.452) | 0.875 ± 0.002 (0.872-0.877) | 0.741 ± 0.054 (0.682-0.789) |
| PyNAS F7 | 3 | 0.548 | 1.27 | yes | 46.8 | 0.536 ± 0.027 (0.513-0.566) | 0.568 ± 0.048 (0.526-0.620) | 0.431 ± 0.026 (0.406-0.458) | 0.517 ± 0.011 (0.505-0.525) | 0.882 ± 0.003 (0.878-0.885) | 0.784 ± 0.028 (0.756-0.812) |
| PyNAS F8 | 3 | 0.678 | 1.56 | yes | 65.0 | 0.554 ± 0.003 (0.551-0.558) | 0.590 ± 0.008 (0.583-0.598) | 0.430 ± 0.009 (0.422-0.439) | 0.520 ± 0.008 (0.511-0.527) | 0.878 ± 0.004 (0.875-0.883) | 0.792 ± 0.067 (0.714-0.836) |
| teacher (ResNet-50 U-Net), per seed | 2 |  |  |  |  | 0.472 ± 0.007 (0.467-0.477) | 0.511 ± 0.002 (0.510-0.513) | 0.420 ± 0.015 (0.409-0.431) | 0.439 ± 0.016 (0.428-0.450) | 0.875 ± 0.001 (0.875-0.876) | 0.543 ± 0.065 (0.497-0.589) |
| teacher, mean of the seeds | 1 |  |  |  |  | 0.485 | 0.529 | 0.438 | 0.448 | 0.880 | 0.565 |

mean ± standard deviation over the seeds (lowest-highest); test split, FP16 (teacher FP32). Sizes: finalists.json (finalists) and notebook 09 (hand-designed U-Nets). Limit: ArgOS App Developer Guide (ARG-IT-USM-E-AOS-250001, issue 2, 17/02/2026), section 7 'Performance test': model size limit 5 MB; app size limit 100 KB; RAM at most 512 MB; at most 2 CPU cores (85 %); output at most 100 MB; execution time depends on the application.


## Per-scene paired comparison of the flown network (notebook 12 scenes)

```
                      other  scenes  flown_mean  other_mean  mean_difference  flown_better  other_better  wilcoxon_p
                         F1      55       0.761       0.734            0.027            36            19       0.021
             F2 (rule pick)      55       0.761       0.738            0.023            42            13       0.000
                         F3      55       0.761       0.740            0.021            40            15       0.002
                         F5      55       0.761       0.727            0.035            40            15       0.002
                         F6      55       0.761       0.729            0.032            44            11       0.000
                         F7      55       0.761       0.758            0.004            27            28       0.953
                         F8      55       0.761       0.755            0.007            26            29       0.598
U-Net EfficientNet-B0, slim      55       0.761       0.739            0.022            34            21       0.015
    U-Net MobileNetV2, slim      55       0.761       0.718            0.043            45            10       0.000
```

## Noise over open sea (reflectance, median over the acquisitions)

```
         sigma            signal                 snr           
level      L1B      L1C      L1B      L1C        L1B        L1C
band                                                           
blue   0.00081  0.00061  0.09107  0.08679  116.07806  145.42662
green  0.00142  0.00111  0.08033  0.07730   57.17517   71.45416
red    0.00109  0.00084  0.06104  0.05855   54.35975   67.33250
re1    0.00325  0.00244  0.09720  0.09413   28.65267   36.45649
re2    0.00848  0.00647  0.20672  0.19831   24.14034   30.04097
re3    0.01016  0.00819  0.24022  0.23279   23.50149   28.69691
nir    0.00611  0.00509  0.23372  0.22535   36.05796   42.14863
```

## Noise per acquisition

```
                scene level  band   sigma  sigma_p25  sigma_p75  signal       snr  blocks                                                      method
IMH03_20260813T122658   L1B  blue 0.00083    0.00075    0.00102 0.09613 115.78705    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1B green 0.00159    0.00144    0.00189 0.08590  53.92673    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1B   red 0.00137    0.00124    0.00171 0.06824  49.63155    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1B   re1 0.00388    0.00344    0.00467 0.10286  26.53947    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1B   re2 0.00854    0.00738    0.01060 0.20845  24.41255    4092 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1B   re3 0.01019    0.00860    0.01334 0.23966  23.51833    3033 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1B   nir 0.00615    0.00492    0.00854 0.22883  37.19350    3069 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1C  blue 0.00064    0.00059    0.00080 0.09198 144.15462    5088 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1C green 0.00126    0.00115    0.00152 0.08292  65.55012    5088 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1C   red 0.00106    0.00096    0.00132 0.06499  61.40316    5088 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1C   re1 0.00293    0.00257    0.00355 0.09892  33.80627    5087 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1C   re2 0.00667    0.00564    0.00823 0.19996  29.97973    5088 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1C   re3 0.00832    0.00685    0.01067 0.23323  28.01834    4244 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1C   nir 0.00517    0.00404    0.00721 0.22118  42.81930    4323 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1B  blue 0.00083    0.00077    0.00094 0.09082 109.36689    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1B green 0.00157    0.00143    0.00179 0.08409  53.72283    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1B   red 0.00109    0.00100    0.00131 0.06507  59.82255    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1B   re1 0.00340    0.00310    0.00407 0.10462  30.76586    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1B   re2 0.00859    0.00764    0.01017 0.20500  23.86813    4090 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1B   re3 0.01053    0.00929    0.01260 0.24077  22.87121    3031 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1B   nir 0.00688    0.00605    0.00822 0.23860  34.69765    3434 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1C  blue 0.00063    0.00059    0.00073 0.08632 137.52853    5139 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1C green 0.00122    0.00111    0.00140 0.07989  65.55292    5139 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1C   red 0.00085    0.00079    0.00103 0.06191  73.26183    5139 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1C   re1 0.00255    0.00227    0.00307 0.09969  39.10671    5136 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1C   re2 0.00653    0.00571    0.00779 0.19667  30.10221    5142 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1C   re3 0.00829    0.00723    0.00999 0.23234  28.01428    4286 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1C   nir 0.00553    0.00482    0.00676 0.22951  41.47796    4687 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1B  blue 0.00091    0.00082    0.00111 0.08134  89.52151    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1B green 0.00175    0.00161    0.00203 0.07689  44.06394    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1B   red 0.00138    0.00125    0.00180 0.05700  41.39337    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1B   re1 0.00400    0.00364    0.00479 0.09379  23.45559    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1B   re2 0.00963    0.00888    0.01101 0.22035  22.88811    4077 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1B   re3 0.01104    0.01017    0.01283 0.25936  23.48466    2783 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1B   nir 0.00707    0.00640    0.00805 0.24696  34.92242    3238 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1C  blue 0.00070    0.00062    0.00086 0.07880 112.15278    5170 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1C green 0.00137    0.00125    0.00162 0.07471  54.71624    5170 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1C   red 0.00104    0.00095    0.00138 0.05518  52.91880    5170 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1C   re1 0.00299    0.00270    0.00365 0.09146  30.60485    5171 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1C   re2 0.00736    0.00673    0.00844 0.21368  29.01693    5166 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1C   re3 0.00857    0.00788    0.01017 0.25186  29.37549    3878 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1C   nir 0.00575    0.00523    0.00665 0.23813  41.43749    4337 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1B  blue 0.00077    0.00070    0.00088 0.08997 116.72350    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1B green 0.00128    0.00118    0.00151 0.08377  65.67485    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1B   red 0.00110    0.00102    0.00130 0.06510  59.08795    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1B   re1 0.00311    0.00283    0.00375 0.10062  32.37344    4096 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1B   re2 0.00841    0.00743    0.01022 0.24269  28.84350    3990 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1B   re3 0.01012    0.00860    0.01253 0.27187  26.86384    1439 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1B   nir 0.00607    0.00526    0.00745 0.26589  43.83885    1990 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1C  blue 0.00059    0.00055    0.00068 0.08636 146.69861    5190 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1C green 0.00100    0.00091    0.00119 0.08055  80.53427    5190 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1C   red 0.00084    0.00079    0.00098 0.06260  74.44485    5190 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1C   re1 0.00233    0.00208    0.00284 0.09680  41.52157    5190 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1C   re2 0.00641    0.00561    0.00790 0.23294  36.36191    5125 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1C   re3 0.00809    0.00693    0.01001 0.26418  32.66162    2487 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1C   nir 0.00502    0.00429    0.00617 0.25733  51.21786    3165 no sea: 10th percentile of the image's blocks (upper bound)
IMH06_20260718T122612   L1B  blue 0.00058    0.00050    0.00067 0.09635 165.32259    1999                                   sea, median of the blocks
IMH06_20260718T122612   L1B green 0.00071    0.00059    0.00081 0.07401 104.95251    1999                                   sea, median of the blocks
IMH06_20260718T122612   L1B   red 0.00089    0.00070    0.00108 0.05549  62.69839    1999                                   sea, median of the blocks
IMH06_20260718T122612   L1B   re1 0.00145    0.00136    0.00156 0.07658  52.71737    1999                                   sea, median of the blocks
IMH06_20260718T122612   L1B   re2 0.00180    0.00169    0.00191 0.09045  50.33709    1999                                   sea, median of the blocks
IMH06_20260718T122612   L1B   re3 0.00177    0.00169    0.00192 0.08940  50.39559    1999                                   sea, median of the blocks
IMH06_20260718T122612   L1B   nir 0.00075    0.00064    0.00087 0.04285  57.12252    1999                                   sea, median of the blocks
IMH06_20260718T122612   L1C  blue 0.00043    0.00036    0.00049 0.09304 217.12836    2712                                   sea, median of the blocks
IMH06_20260718T122612   L1C green 0.00052    0.00046    0.00059 0.07147 136.22421    2712                                   sea, median of the blocks
IMH06_20260718T122612   L1C   red 0.00065    0.00054    0.00077 0.05353  82.13896    2712                                   sea, median of the blocks
IMH06_20260718T122612   L1C   re1 0.00104    0.00098    0.00112 0.07387  70.81546    2712                                   sea, median of the blocks
IMH06_20260718T122612   L1C   re2 0.00129    0.00122    0.00137 0.08718  67.77045    2712                                   sea, median of the blocks
IMH06_20260718T122612   L1C   re3 0.00127    0.00121    0.00140 0.08622  67.63017    2712                                   sea, median of the blocks
IMH06_20260718T122612   L1C   nir 0.00056    0.00049    0.00064 0.04136  73.66950    2712                                   sea, median of the blocks
IMH08_20260815T122819   L1B  blue 0.00078    0.00068    0.00091 0.09132 116.36907    2748                                   sea, median of the blocks
IMH08_20260815T122819   L1B green 0.00084    0.00072    0.00098 0.05081  60.42362    2748                                   sea, median of the blocks
IMH08_20260815T122819   L1B   red 0.00101    0.00085    0.00116 0.02474  24.57367    2748                                   sea, median of the blocks
IMH08_20260815T122819   L1B   re1 0.00172    0.00162    0.00182 0.02659  15.43396    2748                                   sea, median of the blocks
IMH08_20260815T122819   L1B   re2 0.00208    0.00196    0.00220 0.02832  13.61368    2748                                   sea, median of the blocks
IMH08_20260815T122819   L1B   re3 0.00211    0.00203    0.00221 0.02973  14.08891    2748                                   sea, median of the blocks
IMH08_20260815T122819   L1B   nir 0.00084    0.00073    0.00096 0.01357  16.12542    2748                                   sea, median of the blocks
IMH08_20260815T122819   L1C  blue 0.00057    0.00051    0.00065 0.08722 151.80258    3579                                   sea, median of the blocks
IMH08_20260815T122819   L1C green 0.00063    0.00055    0.00072 0.04846  77.35539    3579                                   sea, median of the blocks
IMH08_20260815T122819   L1C   red 0.00075    0.00064    0.00085 0.02357  31.49701    3579                                   sea, median of the blocks
IMH08_20260815T122819   L1C   re1 0.00122    0.00116    0.00129 0.02519  20.63010    3579                                   sea, median of the blocks
IMH08_20260815T122819   L1C   re2 0.00148    0.00139    0.00156 0.02674  18.09532    3579                                   sea, median of the blocks
IMH08_20260815T122819   L1C   re3 0.00150    0.00144    0.00158 0.02803  18.67753    3577                                   sea, median of the blocks
IMH08_20260815T122819   L1C   nir 0.00063    0.00056    0.00070 0.01283  20.49651    3579                                   sea, median of the blocks
```

## Sea found per acquisition (diagnostics)

```
                scene level  valid_px  water_or_shadow_px  water_px  ndwi_gt_0p2_px  nir_lt_0p08_px  nir_median_of_water  mask_px_before_erosion                                     mask_source  mask_px                sea_blocks_per_band                                                      method
IMH03_20260813T122658   L1B  16814269                6344      6344              16            3589             0.079747                     585    network water/shadow, NDWI > 0.1, NIR < 0.12        0                      0,0,0,0,0,0,0 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260813T122658   L1C  21520580                6476      6476              14            7063             0.076453                     746    network water/shadow, NDWI > 0.1, NIR < 0.12        0                      0,0,0,0,0,0,0 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1B  16808708                 981      3804              10               0             0.190823                     271    network water/shadow, NDWI > 0.1, NIR < 0.12        0                      0,0,0,0,0,0,0 no sea: 10th percentile of the image's blocks (upper bound)
IMH03_20260824T122543   L1C  21734888                 454       460             667             766             0.096483                     548 NDWI > 0.3 and NIR < 0.08 (without the network)        0                      0,0,0,0,0,0,0 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1B  16814606                   0         0               0               0                  NaN                       0    network water/shadow, NDWI > 0.1, NIR < 0.12        0                      0,0,0,0,0,0,0 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260716T122525   L1C  21866217                   0         0               0               0                  NaN                       0    network water/shadow, NDWI > 0.1, NIR < 0.12        0                      0,0,0,0,0,0,0 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1B  16810127                 248       248               8               0             0.121049                       0    network water/shadow, NDWI > 0.1, NIR < 0.12        0                      0,0,0,0,0,0,0 no sea: 10th percentile of the image's blocks (upper bound)
IMH04_20260727T122441   L1C  21957164                 371       377               9               0             0.117489                       0    network water/shadow, NDWI > 0.1, NIR < 0.12        0                      0,0,0,0,0,0,0 no sea: 10th percentile of the image's blocks (upper bound)
IMH06_20260718T122612   L1B  16794096             9758806   5029490         9575781         9718347             0.043178                 9726986    network water/shadow, NDWI > 0.1, NIR < 0.12  9474976 1999,1999,1999,1999,1999,1999,1999                                   sea, median of the blocks
IMH06_20260718T122612   L1C  21999373            12735910   5553273        12503291        12694783             0.041524                12697131    network water/shadow, NDWI > 0.1, NIR < 0.12 12420577 2712,2712,2712,2712,2712,2712,2712                                   sea, median of the blocks
IMH08_20260815T122819   L1B  16807041            12268501  12276900        12251011        12263773             0.013671                12255623    network water/shadow, NDWI > 0.1, NIR < 0.12 12063913 2748,2748,2748,2748,2748,2748,2748                                   sea, median of the blocks
IMH08_20260815T122819   L1C  21726748            15836274  15842384        15811795        15832766             0.012946                15818736    network water/shadow, NDWI > 0.1, NIR < 0.12 15603504 3579,3579,3579,3579,3579,3577,3579                                   sea, median of the blocks
```

Noise used for the augmentation and the stress tests: {"sigma": {"blue": 0.000683787657180801, "green": 0.0007730366778559983, "red": 0.0009459731809329242, "re1": 0.0015876195393502712, "re2": 0.0019384209881536663, "re3": 0.0019422862096689641, "nir": 0.0007959687209222466}, "method": "sea", "acquisitions": ["IMH06_20260718T122612", "IMH08_20260815T122819"], "replaced": {}, "note": "L1B, reflectance, median over the acquisitions of the median over 160 m blocks of open sea"}

## Fine-tuning with augmentation

```
{
 "rule": "The augmented network replaces the flown one only if (a) its mean validation score over the three seeds ([Search] fitness, FP16, mean of the validation sets) is not lower than the flown network's mean minus one standard error, and (b) its mean fresh-burn IoU over the perturbations of the labelled stress test on the HEO validation windows (2.5 m) is higher. Of its seeds, the one with the best validation score is exported. The test split is read after the decision, once.",
 "settings": {
  "batch": 16,
  "lr": 0.0002,
  "kd": 0.8,
  "T": 1.0,
  "dice": 0.0
 },
 "augmentation": {
  "zoom": 0.5,
  "shift": 0.5,
  "rebin": 0.3,
  "gain": 0.8,
  "noise": 0.8,
  "shift_px": 2.0,
  "gain_range": 0.1,
  "noise_max": 3.0,
  "gsd_max": 2.9
 },
 "sigma": {
  "blue": 0.0006837876280769706,
  "green": 0.0007730366778559983,
  "red": 0.0009459732100367546,
  "re1": 0.0015876195393502712,
  "re2": 0.0019384210463613272,
  "re3": 0.001942286267876625,
  "nir": 0.0007959686918184161
 },
 "sigma_source": "results/paper_prep2/noise_sigma_l1b.json",
 "steps": 8000,
 "teacher": "burnscar.pool.dequantise_logp",
 "class_weights": [
  0.7007548213005066,
  10.0,
  1.0333945751190186,
  2.212878704071045,
  2.7664735317230225,
  8.91151237487793
 ]
}
```

## Validation (FP16)

```
                                model  val_score  heo_val_labels_fresh_iou  phisat2_val_labels_fresh_iou
flown architecture as trained, seed 0     0.6660                    0.5209                        0.8878
flown architecture as trained, seed 1     0.6443                    0.4810                        0.8885
flown architecture as trained, seed 2     0.7229                    0.6260                        0.8909
                      control, seed 0     0.3420                    0.1227                        0.6902
                      control, seed 1     0.3758                    0.1944                        0.6964
                      control, seed 2     0.4740                    0.2761                        0.7796
                    augmented, seed 0     0.4277                    0.2399                        0.7019
                    augmented, seed 1     0.4937                    0.4113                        0.6795
                    augmented, seed 2     0.4825                    0.3107                        0.7392
```

## Labelled stress test, validation windows at 2.5 m (fresh-burn IoU, mean of the seeds per condition)

```
condition                                                               original  control  augmented
variant                                                                                             
clean                                                                        0.0      0.0        0.0
noise 1 x measured                                                           0.0      0.0        0.0
noise 2 x measured                                                           0.0      0.0        0.0
noise 4 x measured                                                           0.0      0.0        0.0
noise 8 x measured                                                           0.0      0.0        0.0
all bands x 0.8                                                              0.0      0.0        0.0
all bands x 0.9                                                              0.0      0.0        0.0
all bands x 1.1                                                              0.0      0.0        0.0
all bands x 1.2                                                              0.0      0.0        0.0
NIR only x 0.9                                                               0.0      0.0        0.0
NIR only x 1.1                                                               0.0      0.0        0.0
bands shifted 1 px                                                           0.0      0.0        0.0
bands shifted 2 px                                                           0.0      0.0        0.0
bands shifted 5 px                                                           0.0      0.0        0.0
pixel 2.85 m                                                                 0.0      0.0        0.0
red edge binned 2 x 2                                                        0.0      0.0        0.0
L1B-like: 2.85 m, red edge binned, shifts 1 px, gains +-5 %, noise 1 x       0.0      0.0        0.0
```

## Labelled stress test, test windows at 2.5 m (fresh-burn IoU, mean of the seeds per condition)

```
condition                                                               original  control  augmented
variant                                                                                             
clean                                                                        0.0      0.0        0.0
noise 1 x measured                                                           0.0      0.0        0.0
noise 2 x measured                                                           0.0      0.0        0.0
noise 4 x measured                                                           0.0      0.0        0.0
noise 8 x measured                                                           0.0      0.0        0.0
all bands x 0.8                                                              0.0      0.0        0.0
all bands x 0.9                                                              0.0      0.0        0.0
all bands x 1.1                                                              0.0      0.0        0.0
all bands x 1.2                                                              0.0      0.0        0.0
NIR only x 0.9                                                               0.0      0.0        0.0
NIR only x 1.1                                                               0.0      0.0        0.0
bands shifted 1 px                                                           0.0      0.0        0.0
bands shifted 2 px                                                           0.0      0.0        0.0
bands shifted 5 px                                                           0.0      0.0        0.0
pixel 2.85 m                                                                 0.0      0.0        0.0
red edge binned 2 x 2                                                        0.0      0.0        0.0
L1B-like: 2.85 m, red edge binned, shifts 1 px, gains +-5 %, noise 1 x       0.0      0.0        0.0
```

## Decision

The augmented network replaces the flown one only if (a) its mean validation score over the three seeds ([Search] fitness, FP16, mean of the validation sets) is not lower than the flown network's mean minus one standard error, and (b) its mean fresh-burn IoU over the perturbations of the labelled stress test on the HEO validation windows (2.5 m) is higher. Of its seeds, the one with the best validation score is exported. The test split is read after the decision, once.

accepted: **False**; exported seed 1

## Test split (mean and sd over the seeds)

```
,heo_test_labels_fresh_iou,heo_test_labels_fresh_iou,heo_test_labels_burn_iou,heo_test_labels_burn_iou,heo_test_labels_fresh_iou_scene_mean,heo_test_labels_fresh_iou_scene_mean,phisat2_test_labels_fresh_iou,phisat2_test_labels_fresh_iou,phisat2_test_labels_burn_iou,phisat2_test_labels_burn_iou,phisat2_test_labels_fresh_iou_scene_mean,phisat2_test_labels_fresh_iou_scene_mean,s2_test_labels_fresh_iou,s2_test_labels_fresh_iou,s2_test_labels_burn_iou,s2_test_labels_burn_iou,s2_test_labels_fresh_iou_scene_mean,s2_test_labels_fresh_iou_scene_mean
,mean,std,mean,std,mean,std,mean,std,mean,std,mean,std,mean,std,mean,std,mean,std
condition,,,,,,,,,,,,,,,,,,
augmented,0.4031,0.0262,0.4895,0.0084,0.4745,0.0226,0.684,0.0291,0.8561,0.0013,0.6079,0.0251,0.5692,0.0504,0.3701,0.0088,0.5692,0.0504
control,0.406,0.0321,0.4813,0.0184,0.4771,0.0472,0.6886,0.0663,0.853,0.0027,0.5976,0.0616,0.5458,0.115,0.3676,0.0105,0.5458,0.115
original,0.5484,0.0074,0.4317,0.0351,0.5842,0.0167,0.8822,0.0029,0.8536,0.0038,0.8249,0.0061,0.6803,0.0538,0.3958,0.0352,0.722,0.0906

```

## Export

```
{
 "name": "burnscar_pynas_r2f4_aug",
 "seed": 0,
 "ir_mb": 1.918,
 "within_5mb": true,
 "compiled": true,
 "ir_vs_pytorch": [
  {
   "set": "heo_val",
   "largest_difference": 14.651097297668457,
   "same_class": 0.9999977942376664
  },
  {
   "set": "phisat2_val",
   "largest_difference": 7.931760787963867,
   "same_class": 0.7911224365234375
  }
 ],
 "note": null,
 "error": null,
 "accepted_for_flight": false
}
```

## L1B stress test with the measured noise, flown against augmented (burn IoU, pooled / worst)

```
,,pooled_burn_iou,pooled_burn_iou,worst,worst
network,,flown,augmented,flown,augmented
group,variant,,,,
baseline,proper conversion,1.0,1.0,1.0,1.0
skipped steps,no sun term (U = 1),0.9038851595652742,0.9589134205837044,0.7900667875421725,0.8051925422547482
skipped steps,one E_sun for all bands,0.426654348264331,0.5914148182258763,0.0601441471294838,0.0
skipped steps,"raw L1B values / 4094, no conversion",0.0,0.0,0.0,0.0
radiometric error,all bands x 0.8,0.8753966984142613,0.9535756369635235,0.6397732690575832,0.7839033520503659
radiometric error,all bands x 0.9,0.9407437991525167,0.9741631360679984,0.8385477018153727,0.8206617388243577
radiometric error,all bands x 1.1,0.9489282860355422,0.9733054242605357,0.6873968079251513,0.8348608282416836
radiometric error,all bands x 1.2,0.907647136862244,0.9563678022684389,0.275178866263071,0.7872856400485017
radiometric error,NIR only x 0.9,0.913401503375435,0.9709158415841584,0.6513157894736842,0.8145800316957211
radiometric error,NIR only x 1.1,0.8935769415554564,0.9653785277460811,0.5919418922274646,0.733634640618166
band alignment,red edge 2 px off,0.8891989101532146,0.9605145706176245,0.70652598671356,0.8118506493506493
band alignment,red edge 5 px off,0.7909217672991208,0.9161162332874745,0.57157712305026,0.7483676544450025
band alignment,red edge 10 px off,0.7082588692173074,0.8644186880992469,0.1584276354973198,0.6258095466538738
resolution and noise,resolution 5.7 m,0.8200066215180685,0.9484455382037621,0.4918831494987242,0.7312605042016807
resolution and noise,resolution 11.4 m,0.55164780270163,0.8345684692672158,0.0989627735152031,0.248893261190359
resolution and noise,noise 1% reflectance,0.7333446052469235,0.8223630190969813,0.1549071618037135,0.0
resolution and noise,noise 3% reflectance,0.06597166917571379,0.06495859346450979,0.0,0.0
noise (measured),noise 1 x measured,0.9841657062249173,0.9913137001941769,0.9279082468596396,0.8644004482629809
noise (measured),noise 2 x measured,0.9675578427088732,0.9842415142055557,0.8918882072256306,0.8695867359564464
noise (measured),noise 4 x measured,0.9062078101581733,0.9631121955279942,0.7718755454011773,0.7490142553836822
noise (measured),noise 8 x measured,0.7927763426740216,0.8872708366859364,0.1194276279581728,0.0
noise (measured),red edge not binned (noise x 2),0.9813106518191967,0.9906696417936521,0.9411171848308848,0.8661779324055666

```

## L1B against L1C, flown network

```
variant                   u_calc    u_l1c  u_calc_2p5m
pooled_burn_iou            0.702    0.707        0.678
pooled_burn_f1             0.825    0.829        0.808
pooled_burn_precision      0.842    0.848        0.775
pooled_burn_recall         0.809    0.810        0.844
min_burn_iou               0.297    0.297        0.273
max_burn_iou               0.840    0.840        0.847
mean_same_class            0.970    0.972        0.964
burn_ha_l1b_on_l1c_grid  444.861  441.893      504.156
burn_ha_l1c              465.324  465.324      465.324
```

## L1B against L1C, augmented network

```
variant                   u_calc    u_l1c  u_calc_2p5m
pooled_burn_iou            0.884    0.886        0.872
pooled_burn_f1             0.939    0.939        0.932
pooled_burn_precision      0.948    0.952        0.927
pooled_burn_recall         0.929    0.927        0.937
min_burn_iou               0.000    0.000        0.000
max_burn_iou               0.930    0.931        0.925
mean_same_class            0.996    0.996        0.995
burn_ha_l1b_on_l1c_grid  302.955  301.038      312.731
burn_ha_l1c              310.135  310.135      310.135
```

Model size limit: ArgOS App Developer Guide (ARG-IT-USM-E-AOS-250001, issue 2, 17/02/2026), section 7 'Performance test': model size limit 5 MB; app size limit 100 KB; RAM at most 512 MB; at most 2 CPU cores (85 %); output at most 100 MB; execution time depends on the application.
