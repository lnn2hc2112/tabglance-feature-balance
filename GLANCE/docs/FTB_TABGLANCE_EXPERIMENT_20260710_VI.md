# Báo cáo thực nghiệm Feature-Type Bias-Aware TabGLANCE

## 1. Thông tin thực nghiệm

- Tên phương pháp đề xuất: **Feature-Type Bias-Aware TabGLANCE** (`FTB-TabGLANCE`)
- Dataset: Adult Census Income
- Ngày chạy: 2026-07-10
- Run ID:

```text
ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541
```

- Thư mục kết quả:
  [`outputs/ftb_adult_..._20260710_204541`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/)
- Full terminal log:
  [`outputs/ftb_adult_..._20260710_204541.log`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541.log)

## 2. Động lực của hướng nghiên cứu

TabGLANCE tạo một tập nhỏ global counterfactual actions để áp dụng cho các nhóm người. Mục tiêu truyền thống của GLANCE tập trung vào:

1. Effectiveness cao: action giúp nhiều người đổi prediction.
2. Recourse cost thấp: mức thay đổi không quá lớn.
3. Explanation size nhỏ: số global actions ít và dễ diễn giải.

TABCF được dùng làm local counterfactual generator vì hỗ trợ mixed tabular data gồm cả numerical và categorical features. Tuy nhiên, sau khi local counterfactuals được clustering, merging và chọn thành global actions, kết quả vẫn có thể thiên lệch về một loại feature.

Do đó, thực nghiệm này đặt câu hỏi:

> Có thể chọn global counterfactual actions cân bằng hơn giữa numerical và categorical features, trong khi vẫn giữ effectiveness cao, cost hợp lý và theo dõi constraint violations hay không?

Phương pháp mới không tuyên bố tạo fully actionable recourse. Actionability constraints được giữ làm tiêu chí đánh giá và penalty phụ.

## 3. Những thay đổi đã triển khai

### 3.1. Candidate-pool diversification

TABCF được chạy với nhiều local-CF restarts. Trước đây các restart bắt đầu tại cùng latent representation. Phiên bản FTB bổ sung seeded Gaussian latent jitter cho các restart sau restart đầu tiên:

```text
latent_jitter_std = 0.05
```

Flow:

```text
Restart 1: z_start = z_original
Restart 2..10: z_start = z_original + Gaussian noise
```

Restart đầu tiên giữ nguyên cách khởi tạo TABCF gốc. Các restart tiếp theo bắt đầu từ những vị trí latent hơi khác nhau để tăng khả năng tạo candidate actions đa dạng mà không sửa kiến trúc hoặc train lại VAE.

Seed được cố định bằng `seed=42`, do đó diversification vẫn có thể tái lập.

### 3.2. Làm sạch numerical reconstruction noise

VAE decoder có thể sinh numerical delta rất nhỏ, ví dụ:

```text
capital.loss +0.000001
```

Nếu dùng điều kiện `delta != 0`, những sai số floating-point này sẽ bị tính nhầm là numerical feature changes và làm sai sparsity/bias metrics.

FTB canonicalize action bằng threshold phụ thuộc feature range:

```text
threshold(feature)
= max(absolute_tolerance,
      feature_range × tolerance_ratio)
```

Cấu hình trong thực nghiệm:

```text
numerical_change_tolerance_ratio = 0.0001
numerical_change_absolute_tolerance = 0.000001
```

Feature ranges được lấy từ train data:

| Feature | Range |
|---|---:|
| `age` | 73 |
| `capital.gain` | 99.999 |
| `capital.loss` | 4.356 |
| `hours.per.week` | 98 |

Lưu ý: trong `run_config.json`, `capital.gain` được lưu là `99999.0` và `capital.loss` là `4356.0`; dấu chấm trong bảng trên là phân cách hàng nghìn theo cách viết tiếng Việt.

### 3.3. Feature-type metrics

Vì Adult có 4 numerical features và 8 categorical features, không thể đánh giá balance chỉ bằng raw change counts. Metrics được chuẩn hóa theo số feature của từng loại.

Numerical sparsity:

```text
S_num = numerical_changed_count / total_numerical_features
```

Categorical sparsity:

```text
S_cat = categorical_changed_count / total_categorical_features
```

Feature-type bias:

```text
Bias = |S_num - S_cat|
```

Feature-type balance score:

```text
Balance = 1 - Bias
```

Ý nghĩa:

- `Bias` càng thấp càng tốt.
- `Balance` càng cao càng tốt.
- `Bias = 0` nghĩa là tỷ lệ sử dụng numerical và categorical features bằng nhau sau khi chuẩn hóa.
- Metric không ép raw counts phải bằng nhau.

### 3.4. Relative effectiveness gate

Mỗi final cluster có mức effectiveness tối đa khác nhau. Vì vậy, FTB không dùng absolute threshold như `effectiveness >= 0.95`.

Candidate được xét nếu:

```text
candidate_effectiveness
>= rho × maximum_effectiveness_in_cluster
```

Thực nghiệm dùng:

```text
rho = 0.90
```

Điều này đảm bảo candidate FTB giữ ít nhất 90% effectiveness của candidate tốt nhất trong cùng cluster.

### 3.5. FTB selection score

Trong nhóm candidate vượt relative gate, FTB chọn candidate theo score:

```text
FTB Score
= effectiveness_weight × effectiveness
- cost_weight × normalized_cost
- balance_weight × feature_type_bias
- constraint_weight × normalized_violation_count
```

Cấu hình:

```text
effectiveness_weight = 1.0
cost_weight          = 0.2
balance_weight       = 0.5
constraint_weight    = 0.1
```

Balance là objective chính. Constraint violations được tính nhưng không được dùng làm hard filter, vì candidate pools hiện chưa chứa fully valid candidates.

## 4. Cấu hình chạy

```text
dataset                       = adult
model                         = tabcf-mlp
candidate_generator           = tabcf
initial_clusters              = 100
final_clusters                = 4
n_local_cfs                   = 10
max_iter                      = 250
latent_weight                 = 0.5
latent_jitter_std             = 0.05
relative_effectiveness_threshold = 0.90
seed                          = 42
device                        = cpu
```

Hai selection strategies được chạy trên cùng candidate pools:

1. `max-eff`: baseline chọn candidate có effectiveness cao nhất.
2. `feature-type-bias-aware`: phương pháp FTB đề xuất.

Black-box thực tế là pretrained TABCF `BBMLPCLF`, được ghi chính xác trong config là:

```text
model_resolved = tabcf-mlp
```

## 5. Môi trường chạy

```text
Python: 3.10.4
Platform: macOS 15.6 ARM64
PyTorch: 2.1.1
NumPy: 1.23.5
Pandas: 1.5.3
Scikit-learn: 1.1.3
CUDA: False
Device: CPU
```

Nguồn: [`environment_info.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/environment_info.txt)

## 6. Trạng thái hoàn thành

Run đã hoàn tất đầy đủ:

- Không có `Traceback`.
- Không có `ERROR`.
- Không có `KeyboardInterrupt`.
- Log kết thúc bằng danh sách tất cả file đã lưu.
- `errors_and_warnings.txt` rỗng.

Thời gian:

```text
GLANCE explain_group: 7 phút 39 giây
Toàn pipeline:         7 phút 50 giây
```

Phần chiếm phần lớn thời gian là TABCF local counterfactual generation cho 100 cluster × 10 local CF × 250 iterations.

## 7. Kết quả tổng thể

| Metric | TabGLANCE `max-eff` | FTB-TabGLANCE | Thay đổi FTB so với baseline |
|---|---:|---:|---:|
| Global effectiveness | 98,56% | 94,34% | -4,22 điểm phần trăm |
| Số affected instances được flip | 13.309 | 12.739 | -570 |
| Mean recourse cost | 13,2795 | 10,9967 | -17,19% |
| Mean feature-type bias | 0,28125 | 0,18750 | -33,33% |
| Mean balance score | 0,71875 | 0,81250 | +13,04% |
| Mean numerical sparsity | 0,68750 | 0,62500 | -9,09% |
| Mean categorical sparsity | 0,40625 | 0,43750 | +7,69% |
| Hard violation count | 9 | 10 | +1 |
| Average violations/action | 2,25 | 2,50 | +0,25 |
| Actionability violation rate | 100% | 100% | Không đổi |

Nguồn: [`comparison_metrics.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/comparison_metrics.csv)

### 7.1. Ý nghĩa của kết quả

FTB đạt đúng hai mục tiêu chính:

1. Feature-type bias giảm 33,33%.
2. Mean recourse cost giảm 17,19%.

Effectiveness vẫn cao hơn 94%, nhưng giảm 4,22 điểm phần trăm so với max-eff. Điều này tương ứng với 570 affected instances ít được flip hơn.

Constraint performance chưa được cải thiện. Violation rate vẫn là 100%, và tổng hard violations tăng từ 9 lên 10.

Do đó, đây là một kết quả **promising proof-of-concept**, chưa phải cấu hình tối ưu cuối cùng.

## 8. Feature utilization thay đổi như thế nào?

Baseline `max-eff`:

```text
Numerical changes   = 11
Categorical changes = 13
Total changes       = 24
```

FTB:

```text
Numerical changes   = 10
Categorical changes = 14
Total changes       = 24
```

FTB không giảm tổng số lượt feature bị thay đổi. Nó phân phối lại changes:

- giảm numerical utilization;
- tăng categorical utilization;
- ưu tiên các tổ hợp có normalized num/cat sparsity gần nhau hơn;
- đồng thời chọn numerical changes có recourse cost thấp hơn.

Vì vậy, balance và cost tốt hơn không có nghĩa là action sparse hơn về tổng số feature.

## 9. Phân tích từng final cluster

### 9.1. Cluster 0 — FTB giữ nguyên baseline

```text
Cluster size: 2.829
Selected action ID: 2
Effectiveness: 68,61%
Cost: 8,9489
Bias: 0,125
Balance: 0,875
Violations: 2
```

Action:

```text
age +10,95
hours.per.week +46,41
education -> Bachelors
occupation -> Prof-specialty
native.country -> Other
```

FTB và max-eff chọn cùng action vì candidate tốt nhất đã có bias thấp và FTB score phù hợp.

### 9.2. Cluster 46 — Balance tốt hơn, constraint xấu hơn

| Metric | Max-eff | FTB |
|---|---:|---:|
| Effectiveness | 98,47% | 96,45% |
| Cost | 16,8800 | 16,3816 |
| Bias | 0,375 | 0,250 |
| Balance | 0,625 | 0,750 |
| Violations | 2 | 3 |

FTB action:

```text
age +5,07
capital.loss +3.643,30
hours.per.week +34,56
education -> Doctorate
marital.status -> Separated
occupation -> Transport-moving
native.country -> Other
```

FTB giảm bias và cost nhưng thêm thay đổi `marital.status`, làm violation count tăng từ 2 lên 3. `education -> Doctorate` cũng được báo là một high-effort semi-actionable change.

Đây là cluster làm tổng hard violations tăng từ 9 lên 10.

### 9.3. Cluster 88 — Nguồn chính của cost/bias improvement

| Metric | Max-eff | FTB |
|---|---:|---:|
| Effectiveness | 99,87% | 91,97% |
| Cost | 20,9224 | 11,2997 |
| Bias | 0,500 | 0,250 |
| Balance | 0,500 | 0,750 |
| Violations | 3 | 3 |

FTB action:

```text
age -2,77
capital.gain -1.264
hours.per.week +73,41
education -> Assoc-acdm
marital.status -> Married-civ-spouse
occupation -> Exec-managerial
native.country -> Other
```

Cluster 88 tạo trade-off lớn nhất:

- Cost giảm khoảng 46%.
- Bias giảm một nửa.
- Effectiveness giảm gần 8 điểm phần trăm.

Candidate này vẫn thiếu thực tế do giảm tuổi, tăng hơn 73 giờ làm mỗi tuần và thay đổi marital/native-country features.

### 9.4. Cluster 90 — Cost thấp hơn nhưng bias không đổi

| Metric | Max-eff | FTB |
|---|---:|---:|
| Effectiveness | 62,48% | 58,69% |
| Cost | 17,9727 | 14,7883 |
| Bias | 0,125 | 0,125 |
| Balance | 0,875 | 0,875 |
| Violations | 2 | 2 |

FTB action:

```text
age +44,57
hours.per.week +58,66
education -> Bachelors
occupation -> Prof-specialty
native.country -> Other
```

Trong cluster này, FTB không cải thiện balance. Action được chọn chủ yếu vì cost thấp hơn, đổi lại effectiveness giảm 3,79 điểm phần trăm.

Nguồn chi tiết:

- [`selected_actions_readable.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/selected_actions_readable.txt)
- [`feature_type_balance_report.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/feature_type_balance_report.csv)

## 10. Phân tích candidate pool

| Cluster | Candidate count | FTB eligible (`rho=0.90`) | Eligible rate | Min bias | Min eligible bias |
|---|---:|---:|---:|---:|---:|
| 0 | 110 | 2 | 1,82% | 0,125 | 0,125 |
| 46 | 350 | 15 | 4,29% | 0,125 | 0,250 |
| 88 | 450 | 2 | 0,44% | 0,125 | 0,250 |
| 90 | 90 | 18 | 20,00% | 0,125 | 0,125 |
| **Tổng** | **1.000** | **37** | **3,70%** | — | — |

Tất cả FTB selected actions đều vượt gate:

```text
ftb_gate_fallback_count = 0
```

Candidate pool chứa:

- 64 feature-change masks;
- 144 categorical-action patterns.

Điều này cho thấy pool có nhiều kiểu action khác nhau. Tuy nhiên, chỉ 3,7% candidate giữ được ít nhất 90% cluster-best effectiveness.

Cluster 88 là bottleneck rõ nhất:

```text
450 total candidates
2 eligible candidates
```

Candidate có bias thấp tồn tại, nhưng phần lớn không đủ effectiveness. Đây là giới hạn khiến FTB phải đánh đổi effectiveness để lấy cost/balance.

Chưa thể kết luận latent jitter tốt hơn no-jitter vì chưa có control run cùng cấu hình với:

```text
latent_jitter_std = 0
```

Nguồn:

- [`candidate_pool_summary.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/candidate_pool_summary.csv)
- [`candidate_actions_by_cluster.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/candidate_actions_by_cluster.json)

## 11. Constraint-aware evaluation

Cả bốn cluster đều có:

```text
valid_candidate_count = 0
min_violation_count = 2
```

Hard feature violations của selected FTB actions:

- `age`: xuất hiện trong cả 4 action.
- `native.country`: xuất hiện trong cả 4 action.
- `marital.status`: xuất hiện trong 2 action.

Kết quả:

```text
Actionability violation rate = 100%
Hard violation count         = 10
Average violations/action    = 2,5
```

Các soft warnings phổ biến:

- `hours.per.week change greater than 40`;
- `very large capital.gain/loss change`;
- `education -> Doctorate is high-effort semi-actionable`.

Vì vậy, các output nên được gọi là **global counterfactual explanations**, chưa nên gọi là actionable recourse recommendations.

Nguồn: [`actionability_violation_report.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/actionability_violation_report.csv)

## 12. Đánh giá giả thuyết thực nghiệm

### Giả thuyết 1

> FTB-TabGLANCE có thể giảm feature-type bias.

**Kết quả:** Được hỗ trợ trong run này.

```text
0,28125 -> 0,18750
Giảm 33,33%
```

### Giả thuyết 2

> FTB-TabGLANCE có thể giảm cost.

**Kết quả:** Được hỗ trợ trong run này.

```text
13,2795 -> 10,9967
Giảm 17,19%
```

### Giả thuyết 3

> FTB-TabGLANCE duy trì effectiveness gần baseline.

**Kết quả:** Được hỗ trợ một phần.

Effectiveness vẫn cao hơn 94%, nhưng giảm 4,22 điểm phần trăm. Mức giảm này lớn hơn mục tiêu mong muốn khoảng 1–2 điểm phần trăm.

### Giả thuyết 4

> Constraint-aware penalty không làm constraint performance xấu hơn.

**Kết quả:** Không được hỗ trợ.

```text
Hard violations: 9 -> 10
Violation rate:  100% -> 100%
```

Nguyên nhân chính là `constraint_weight=0.1` chưa đủ để ngăn cluster 46 chọn candidate có thêm một hard violation.

## 13. Hạn chế của thực nghiệm

1. Chỉ mới chạy một seed (`42`).
2. Chỉ chạy trên Adult dataset.
3. Chưa có control run `latent_jitter_std=0` để cô lập tác động của diversification.
4. Chưa thực hiện weight/rho ablation đầy đủ.
5. Candidate pools không có fully valid actionability candidate.
6. Candidate pool của cluster 88 có rất ít high-effectiveness balanced candidates.
7. Feature-type balance không đảm bảo causal validity, plausibility hoặc real-world feasibility.
8. Một số selected actions vẫn có giá trị phi thực tế, đặc biệt với age, hours per week, capital gain/loss và native country.

## 14. Bước tiếp theo đề xuất

### 14.1. Thêm no-worse-than-baseline constraint guard

Trong mỗi cluster, chỉ cho FTB chọn candidate thỏa:

```text
candidate.violation_count
<= max_eff_candidate.violation_count
```

Guard này sẽ ngăn cluster 46 tăng từ 2 lên 3 hard violations.

### 14.2. Post-hoc tune trên candidate pool hiện tại

Candidate pool đã được lưu nên chưa cần chạy lại TABCF ngay. Nên thử:

```text
rho ∈ {0.90, 0.92, 0.95, 0.98}
balance_weight ∈ {0.25, 0.40, 0.50}
constraint_weight ∈ {0.10, 0.20, 0.30}
```

Mục tiêu:

- Effectiveness giảm không quá 1–2 điểm phần trăm.
- Bias thấp hơn baseline rõ rệt.
- Cost không cao hơn baseline.
- Hard violations không cao hơn baseline.

### 14.3. Diversification ablation

So sánh cùng config và seed:

```text
latent_jitter_std = 0.00
latent_jitter_std = 0.05
```

Metrics cần so sánh:

- số unique feature masks;
- số unique categorical patterns;
- FTB eligible candidate count;
- min eligible bias;
- global effectiveness/cost/bias sau selection.

### 14.4. Multi-seed evaluation

Sau khi chốt weights và guard, chạy ít nhất ba seed để báo cáo mean ± standard deviation.

### 14.5. Nhiều dataset

Nếu thời gian cho phép, nên thêm dataset có tỷ lệ numerical/categorical khác Adult để chứng minh feature-type bias-aware selection không chỉ phù hợp cho một dataset.

## 15. Kết luận

Run đầu tiên của FTB-TabGLANCE cho thấy hướng nghiên cứu có tính khả thi:

> So với max-effectiveness selection, FTB-TabGLANCE giảm feature-type bias 33,33% và mean recourse cost 17,19%, trong khi giữ global effectiveness ở mức 94,34%.

Tuy nhiên, sự cải thiện này phải đánh đổi 4,22 điểm phần trăm effectiveness và chưa cải thiện constraint violations. Vì vậy, kết quả nên được xem là proof-of-concept và là cơ sở cho post-hoc tuning, constraint guard và diversification ablation tiếp theo.

## 16. Danh sách output files

| File | Ý nghĩa |
|---|---|
| [`comparison_metrics.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/comparison_metrics.csv) | So sánh metrics tổng thể giữa max-eff và FTB |
| [`feature_type_balance_report.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/feature_type_balance_report.csv) | Metrics num/cat, bias và score theo cluster |
| [`candidate_pool_summary.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/candidate_pool_summary.csv) | Tóm tắt pool size, eligibility, min bias và violations |
| [`candidate_actions_by_cluster.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/candidate_actions_by_cluster.json) | Toàn bộ 1.000 candidate actions |
| [`selected_actions_comparison.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/selected_actions_comparison.json) | Selected action records theo strategy |
| [`selected_actions_readable.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/selected_actions_readable.txt) | Bản selected actions dễ đọc |
| [`actionability_violation_report.csv`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/actionability_violation_report.csv) | Constraint violations và soft warnings |
| [`final_clusters.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/final_clusters.json) | Thành viên của 4 final clusters |
| [`run_config.json`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/run_config.json) | Cấu hình tái lập thực nghiệm |
| [`environment_info.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/environment_info.txt) | Python, OS và dependency versions |
| [`errors_and_warnings.txt`](../outputs/ftb_adult_i100_f4_cfs10_iter250_latent05_jitter005_rho090_bw050_cw010_seed42_20260710_204541/errors_and_warnings.txt) | Lỗi/cảnh báo cấp pipeline; file rỗng trong run này |

