# Giải thích kết quả thực nghiệm Actionable TabGLANCE

## 1. Cấu hình thực nghiệm

Thực nghiệm được chạy trên bộ dữ liệu Adult với cấu hình chính:

- Số người cần recourse: `13.503`
- Số cụm ban đầu: `100`
- Số cụm cuối cùng: `4`
- Số local counterfactual mỗi lần tìm kiếm: `10`
- `max_iter = 250`
- `latent_weight = 0.5`
- `seed = 42`
- Thời gian chạy: khoảng `7 phút`

Ba chiến lược chọn global action được so sánh:

1. `max-eff`: ưu tiên action có effectiveness cao nhất.
2. `actionable-cost-aware`: cân bằng effectiveness, cost và số vi phạm actionability.
3. `actionable-filter-cost-threshold`: ưu tiên candidate hợp lệ, sau đó xét effectiveness và cost.

## 2. Kết quả chính

| Phương pháp | Global effectiveness | Mean recourse cost | Actionability violation rate | Số vi phạm trung bình mỗi action |
|---|---:|---:|---:|---:|
| TabGLANCE `max-eff` | 96,61% | 12,10 | 100% | 2,25 |
| Actionable `cost-aware` | 94,12% | 12,31 | 100% | 2,00 |
| Actionable `filter` | 96,10% | 12,92 | 100% | 2,00 |

### Nhận xét dễ hiểu

Chương trình đã chạy thành công và tìm được bốn global action cho bốn cụm cuối cùng. Các action này giúp thay đổi dự đoán cho khoảng 94–97% số người cần recourse, nên xét riêng về khả năng đổi kết quả dự đoán thì kết quả khá cao.

Hai chiến lược Actionable mới đã giảm số vi phạm trung bình từ `2,25` xuống `2,00` trên mỗi action. Chúng cũng tránh được việc chọn `marital.status` mà phương pháp `max-eff` đã chọn.

Tuy nhiên, cả ba phương pháp vẫn có actionability violation rate bằng `100%`. Điều này có nghĩa là mỗi global action được chọn vẫn thay đổi ít nhất một feature không được phép thay đổi. Vì vậy, kết quả hiện tại mới là **actionability-aware selection** hoặc **less-violating selection**, chưa phải fully actionable recourse.

## 3. Vì sao chưa đủ actionable?

### Giải thích dễ hiểu

Hãy tưởng tượng TabCF tạo ra một thực đơn gồm nhiều phương án. Actionable TabGLANCE được giao nhiệm vụ chọn phương án không chứa thành phần bị cấm.

Vấn đề là mọi phương án trong thực đơn đều chứa ít nhất hai thành phần bị cấm. Vì thế, bộ chọn chỉ có thể lấy phương án “ít vi phạm nhất”, chứ không thể chọn được phương án hoàn toàn hợp lệ.

Ví dụ, TabCF có thể đề xuất:

```text
age +20
hours.per.week +15
native.country -> Other
education -> Bachelors
```

Action này có thể giúp mô hình đổi dự đoán thu nhập từ `<=50K` sang `>50K`. Nhưng người dùng không thể chủ động tăng tuổi thêm 20 năm hoặc thay đổi quốc gia xuất thân. Vì vậy action vẫn bị đánh dấu là không hợp lệ.

### Bằng chứng từ candidate pool

| Cluster | Tổng candidate | Candidate hợp lệ | Số vi phạm nhỏ nhất |
|---|---:|---:|---:|
| 30 | 230 | 0 | 2 |
| 46 | 270 | 0 | 2 |
| 64 | 200 | 0 | 2 |
| 90 | 300 | 0 | 2 |

`valid_candidate_count = 0` không có nghĩa là TabCF không sinh được candidate. TabCF đã sinh từ 200 đến 300 candidate cho mỗi cụm, nhưng không candidate nào thỏa mãn điều kiện:

```text
violation_count = 0
```

Hai hard feature xuất hiện trong vi phạm của tất cả các cụm là:

- `age`
- `native.country`

Một số candidate còn thay đổi:

- `marital.status`
- `relationship`
- `sex`

### Giải thích kỹ thuật

Flow hiện tại là:

```text
TabCF sinh candidate không có actionability constraint
                         |
                         v
Candidate pool chứa các action đổi age/native.country
                         |
                         v
Actionability module đánh giá và chọn candidate
                         |
                         v
Không candidate nào có violation_count = 0
                         |
                         v
Selection phải fallback sang candidate ít vi phạm nhất
```

Actionability hiện được áp dụng chủ yếu tại bước **selection**, sau khi TabCF đã sinh xong candidate. Trong khi đó, TabCF/VAE tối ưu khả năng đổi prediction và tái tạo toàn bộ feature, nhưng chưa được yêu cầu khóa các feature immutable hoặc non-actionable.

Do đó, dù chiến lược chọn action có thay đổi, candidate pool đầu vào vẫn không chứa fully valid candidate.

Tăng `max_iter`, tăng số candidate hoặc thay đổi `latent_weight` chưa giải quyết trực tiếp vấn đề này. Các tham số đó có thể giúp tìm kiếm nhiều hơn, nhưng không tự động ngăn TabCF thay đổi feature bị cấm.

## 4. Ý nghĩa của kết quả hiện tại

Kết quả hiện tại không phải là một thực nghiệm thất bại. Nó chứng minh một điểm quan trọng:

> Chỉ thêm actionability vào bước chọn global action là chưa đủ nếu candidate generator không sinh ra candidate hợp lệ.

Actionable selection đã giảm mức vi phạm:

```text
2,25 -> 2,00 vi phạm/action
```

Nhưng chưa đạt mục tiêu cuối cùng:

```text
Valid candidate: 0
Actionability violation rate: 100%
```

Vì vậy, ở giai đoạn hiện tại nên mô tả phương pháp là **actionability-aware TabGLANCE selection**, chưa nên kết luận là đã tạo được fully actionable recourse.

## 5. Hướng cải thiện tiếp theo

### 5.1. Cách dễ hiểu

#### Bước 1 — Repair candidate hiện có

Với mỗi candidate do TabCF sinh ra, loại bỏ thay đổi trên các feature bị cấm.

Ví dụ:

```text
Candidate ban đầu:
age +20
hours.per.week +15
native.country -> Other
education -> Bachelors

Candidate sau repair:
age: giữ nguyên
hours.per.week +15
native.country: giữ nguyên
education -> Bachelors
```

Sau đó chạy lại black-box model:

- Nếu prediction vẫn chuyển sang lớp mong muốn thì giữ candidate.
- Nếu prediction không đổi thì loại candidate.

Đây là bước nên làm trước vì có thể sử dụng lại candidate pool hiện tại và chưa cần train lại VAE.

#### Bước 2 — Nếu repair chưa đủ

Sửa TabCF để ngay từ đầu chỉ được phép thay đổi các feature có thể hành động, chẳng hạn:

- `education`
- `occupation`
- `workclass`
- `hours.per.week`

Và không được thay đổi:

- `age`
- `sex`
- `race`
- `native.country`
- `marital.status`
- `relationship`

#### Bước 3 — Chạy thực nghiệm so sánh

Nên so sánh ít nhất ba phiên bản:

1. TabGLANCE gốc.
2. Actionable selection hiện tại.
3. Actionable generation/repair kết hợp với selection.

Các chỉ số cần báo cáo:

- Global effectiveness.
- Mean recourse cost.
- Actionability violation rate.
- Valid-candidate rate.
- Valid recourse coverage: tỷ lệ người nhận được action vừa hợp lệ vừa hiệu quả.
- Số vi phạm trung bình trên mỗi action.
- Số cụm có ít nhất một valid candidate.

### 5.2. Cách kỹ thuật

#### Hướng A — Candidate repair

Với mỗi candidate action:

1. Xác định hard-invalid features.
2. Đặt numerical delta của hard feature về `0`.
3. Đặt categorical action của hard feature thành no-op.
4. Áp dụng repaired action lên các instance trong cluster.
5. Chạy lại black-box prediction.
6. Tính lại effectiveness, cost và violation count.
7. Chỉ giữ candidate có `violation_count == 0` và effectiveness đạt ngưỡng yêu cầu.

Pseudo-code:

```python
repaired_action = action.copy()

for feature in hard_invalid_features:
    repaired_action[feature] = no_change

effectiveness = evaluate(repaired_action, cluster, model)

if violation_count(repaired_action) == 0 and effectiveness >= threshold:
    valid_pool.append(repaired_action)
```

#### Hướng B — Constrained TabCF generation

Nếu repair làm giảm effectiveness quá nhiều, cần đưa actionability constraint vào candidate generator:

- Tạo mask cho immutable/non-actionable features.
- Sau khi decoder sinh counterfactual, project hard features về giá trị gốc.
- Chỉ tối ưu các actionable hoặc semi-actionable features.
- Thêm penalty cho actionability violations.
- Kiểm tra prediction sau bước projection.

Ví dụ:

```python
decoded_cf = decoder(z)
decoded_cf[immutable_features] = original[immutable_features]

loss = prediction_loss + proximity_loss + actionability_penalty
```

#### Hướng C — Xác định protocol actionability

Nên báo cáo riêng hai protocol:

- **Strict protocol:** khóa hoàn toàn `age`, `sex`, `race`, `native.country`, `marital.status`, `relationship`.
- **Relaxed protocol:** cho phép một số feature semi-actionable thay đổi theo giới hạn và hướng hợp lý.

Ví dụ constraint theo feature:

- `age`: giữ nguyên đối với recourse tức thời; nếu xét dài hạn thì chỉ được tăng.
- `education`: chỉ được tăng theo thứ tự học vấn hợp lý.
- `hours.per.week`: nằm trong khoảng thực tế.
- `capital.gain` và `capital.loss`: giới hạn mức thay đổi.
- `sex`, `race`, `native.country`: luôn giữ nguyên.

Không nên nới constraint chỉ để tăng kết quả. Mỗi protocol cần được định nghĩa và báo cáo rõ ràng.

## 6. Thứ tự triển khai đề xuất

```text
1. Repair candidate hiện tại
2. Re-evaluate effectiveness và cost
3. Đo valid-candidate rate sau repair
4. Nếu valid pool vẫn quá nhỏ, triển khai constrained TabCF
5. So sánh baseline, selection-only và constrained/repair
6. Sau đó mới tune max_iter, alpha, beta, gamma và tau
```

Ở thời điểm hiện tại chưa cần tăng `max_iter` lên `5000`. Vấn đề chính là candidate generator chưa tuân thủ actionability constraint, không phải thời gian tìm kiếm chưa đủ dài.

