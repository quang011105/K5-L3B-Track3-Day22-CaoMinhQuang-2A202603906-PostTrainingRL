# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Xem phần môi trường bên dưới. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Xem phần dữ liệu và calibration bên dưới. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem phần phân tích train bên dưới. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem phần CP4 bên dưới. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Xem phần CP5 bên dưới. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Đã làm S1, S2 (`clip_higher.yaml`), S3 (JSON verifier) và S4 (`Dr. GRPO`); xem phần Bonus bên dưới và thư mục `submission/stretch/`. |

## Môi trường và nguồn run

Fork của học viên Cao Minh Quang, MSSV 2A202603906, lớp L3B, có các commit CPU `ee800c4` (CP0), `8d1164f` (CP1), `b39efd5` (CP2), `3c44651` (CP3), khóa protocol `da2ea7d`, và đánh giá held-out `62532f0`. Run GPU dùng code được lưu ở CP3, đã chấm lại reward và advantage bằng code local qua `trace`. [Fork GitHub](https://github.com/quang011105/K5-L3B-Track3-Day22-CaoMinhQuang-2A202603906-PostTrainingRL)

Nguồn `results/preflight.json` ghi Python local 3.12.0, pytest 8.4.2 và PyYAML 6.0.3. Nguồn `results/own/manifest.json`, trường `train.grpo.hardware` và `train.dapo.hardware`, ghi Tesla T4 sm_75, fp16, Python 3.13.16, torch 2.11.0+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, datasets 5.2.0 và accelerate 1.16.0. Cả hai profile dùng seed 22, model `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, 60 bước và LoRA r=16. Thời gian GRPO là 1.024,52 giây, DAPO 1.364,66 giây theo `wall_seconds` trong manifest. Smoke test DAPO 2 bước nằm ở thư mục tạm riêng, không dùng làm bằng chứng run chính.

GRPO và DAPO được train trong phiên tương tác Kaggle, xuất gói dev rồi tải về laptop. Notebook held-out chạy qua API sau khi commit khóa protocol đã được push. Model, adapter và log của cả hai pha được kiểm qua SHA-256 trong manifest. Các notebook chạy riêng tư trên tài khoản của học viên. [Notebook train và dev](https://www.kaggle.com/code/caominhquang011105/day22-rlvr-cp3), [notebook held-out](https://www.kaggle.com/code/caominhquang011105/day22-rlvr-cp4-heldout)

## Dữ liệu và calibration

Nguồn `results/data/manifest.json` ghi generator seed và sampling seed đều là 22. Pool có 1.200 bài thuộc `pack_damage`, `restock`, `shortfall`, `three_batches`; dev có 160 bài, mỗi họ 40 bài. Held-out có 200 bài thuộc `two_channels` và `two_sites`, mỗi họ 100 bài. `expr_fingerprint` chuẩn hóa cây biểu thức, sắp toán hạng của phép cộng và nhân, giữ thứ tự phép trừ. Split loại trùng toàn cục theo ID, hash prompt và fingerprint, sắp theo ID để tái lập hash. Test CP1 xác nhận hash khớp `data/expected/public.json`.

Mỗi profile dùng 240 ID. GRPO lấy ngẫu nhiên từ pool, có 65 bài `pack_damage`, 60 `restock`, 59 `shortfall`, 56 `three_batches`. DAPO lọc các bài có 1 ≤ c ≤ 7 trên 8 mẫu Base và ưu tiên c gần 4, lấy luân phiên theo họ, đạt 60 ID mỗi họ. Danh sách đầy đủ ở `results/calibration.json` và `results/data/train_dapo.jsonl`.

Với p̂=c/8, xác suất Bernoulli độc lập cả nhóm G=8 đồng điểm là p̂^8+(1−p̂)^8. Trung bình đều trên 240 ID của từng tập, `results/calibration.json.predicted_zero_std` cho GRPO 42,27459555% và DAPO 2,77216211%. Đây là dự đoán từ correctness Base trước train. Reward train còn có format và phạt độ dài, model thay đổi theo bước, và Dynamic Sampling thay phân phối nhóm, nên dự đoán không bằng trực tiếp metric train.

## Phân tích train và trace

Các giá trị sau lấy từ dòng `step` tương ứng trong `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Ba cột tỷ lệ dùng đơn vị phần trăm. Entropy giữ đơn vị số đo token của trainer, các giá trị được làm tròn khi trình bày.

| Profile | Step | frac_reward_zero_std (%) | completions/clipped_ratio (%) | entropy | clip_ratio/region_mean (%) |
|---|---|---|---|---|---|
| GRPO | 1 | 25 | 0 | 0,095325 | 0 |
| GRPO | 10 | 0 | 0 | 0,124278 | 1,628496 |
| GRPO | 60 | 75 | 0 | 0,099035 | 0 |
| DAPO | 1 | 0 | 0 | 0,137888 | 0 |
| DAPO | 10 | 50 | 0 | 0,164347 | 1,939978 |
| DAPO | 60 | 100 | 0 | 0,005079 | 0 |

Step 1 GRPO có zero-std 25%, thấp hơn dự đoán 42,2746%; DAPO có 0%, thấp hơn dự đoán 2,7722%. Mỗi batch chỉ cần bốn nhóm, nên dao động đầu run lớn. Cuối run, nhiều nhóm cùng đúng làm zero-std tăng, đạt 75% GRPO và 100% DAPO ở step 60. Trong DAPO, log của trainer tích lũy các vòng sinh ứng viên trước khi ghép batch, vì vậy cần đọc thêm `ds/signal_rate` và kế hoạch sampling khi giải thích tỷ lệ này. Nguồn là `gpu/dynamic_sampling.py` và `results/own/manifest.json.train.dapo.dynamic_sampling`.

Kế hoạch DAPO cuối cùng trong manifest sinh 12 nhóm qua ba vòng, không giữ được nhóm có tín hiệu và bù bốn nhóm zero-std. Điều này cho thấy lọc offline và sampling online vẫn có thể hết tín hiệu khi model đạt reward tối đa trên các prompt đã chọn. Tỷ lệ completion bị cắt trong các dòng log ở bảng là 0; đây là metric khác với tỷ lệ token bị clip. Ở step 10, clipping đã tác động đến khoảng 1,63% token GRPO và 1,94% token DAPO. Entropy DAPO giảm về khoảng 0,005 ở step 60, đi cùng output tập trung hơn. Cần đối chiếu kết quả dev và held-out để đánh giá lợi ích thực tế.

`num_iterations=2` dùng mỗi batch rollout cho hai bước cập nhật. Cả hai file log có 60 dòng, trong đó 30 dòng có `rollout_reused=True`. Ví dụ step 1 có `False`, step 2 có `True`. Bước sinh mới bắt đầu với ratio gần 1, bước dùng lại rollout có thể có ratio khác 1 sau cập nhật model. Nguồn cấu hình và cờ reuse nằm trong manifest và hai file log.

Reward tách thành correctness C1, format tối đa 0,1 và DAPO có phạt độ dài từ 0 đến −1. Trên 960 completion raw GRPO, trung bình các thành phần lần lượt là 0,88854167 và 0,09916667. Trên 2.272 completion raw DAPO, các trung bình là correctness 0,94322183, format 0,09977993 và overlong −0,00011004. Mẫu số ở đây là completion đã sinh, bao gồm ứng viên DAPO bị loại, lấy từ `results/own/*_rollouts.jsonl`. Đây không phải phép so sánh cùng phân phối prompt. Trong manifest, correctness trung bình năm step đầu và cuối lần lượt là 0,5875 và 0,9875 cho GRPO, 0,4625 và 0,9875 cho DAPO. Ở step 60, cả hai reward log đều bằng correctness 1,0 hoặc 0,96875 cộng format 0,1, không có phạt độ dài ở nhóm được recorder ghi. Các số này cho thấy correctness đóng góp chính vào mức tăng reward, còn format đã gần tối đa từ sớm.

`results/trace.json` chấm lại mỗi profile một nhóm có tín hiệu và một nhóm zero-std. GRPO có `pack_damage-0116` ở step rollout 9 và `shortfall-0112` ở step 11. DAPO có `restock-0200` và `restock-0205`, cùng ở step 9. Mỗi nhóm có tám sample; reward thành phần, tổng reward và advantage tính lại khớp bản ghi train. Nhóm zero-std có advantage bằng 0.

## CP4 — Đánh giá dev và khóa ngưỡng

Nguồn là `results/dev.json`, chấm lại từ `results/own/dev.jsonl`. Dev gồm 160 ID thuộc bốn họ, mỗi họ 40 ID. Mỗi checkpoint có bốn mẫu thường và một mẫu greedy cho mỗi ID. Pass@k lấy trung bình đều trên 160 ID, greedy accuracy dùng 160 mẫu greedy, format rate dùng toàn bộ 800 completion của checkpoint.

| Checkpoint | Pass@1 | Pass@4 | Greedy accuracy | Format rate |
|---|---|---|---|---|
| Base | 55,46875% | 81,25% | 54,375% | 99,375% |
| GRPO | 98,4375% | 100% | 100% | 99,625% |
| DAPO | 99,6875% | 100% | 100% | 100% |

Paired bootstrap phân tầng theo họ, 2.000 lần với seed 2209, cho chênh lệch pass@1 GRPO − Base là 42,96875 điểm phần trăm, CI 95% [38,4375; 47,34375]. DAPO − Base là 44,21875 điểm phần trăm, CI [39,84375; 48,4375]. DAPO − GRPO là 1,25 điểm phần trăm, CI [0,15625; 2,34375]. Các giá trị lấy từ `comparisons` trong `results/dev.json`.

Chọn trước held-out các ngưỡng trong `ACCEPTANCE.yaml`. Mức tăng pass@1 tối thiểu 0,03 đặt yêu cầu cải thiện có ý nghĩa thực tế. Cận dưới CI của mức tăng pass@1 phải lớn hơn 0 để có bằng chứng cải thiện. Mức tăng pass@4 tối thiểu 0 giữ khả năng tìm lời giải qua nhiều mẫu. Format rate tối thiểu 0,99 giữ hợp đồng đầu ra, phù hợp mức 0,99375 của Base trên dev. Cho phép mỗi họ giảm tối đa 0,05 để hạn chế suy giảm cục bộ. Cả hai checkpoint đạt các ngưỡng trên dev.

CI phản ánh việc lấy mẫu lại ID trong các họ đã quan sát, chưa bao quát biến thiên giữa các seed train hoặc mọi họ bài mới. Hai profile khác nhau về dữ liệu, clip, loss, mask, reward và sampling, nên phép so sánh này chưa xác định tác động riêng của từng thành phần.

## CP4 — Kết quả held-out

Protocol được khóa tại commit `da2ea7d` trước khi sinh held-out. Nguồn kết quả là `results/metrics.json`, chấm lại từ `results/own/heldout.jsonl`, đủ 200 ID thuộc hai họ mới, mỗi họ 100 ID. Mỗi checkpoint có 800 mẫu thường và 200 mẫu greedy, tổng cộng 3.000 completion cho ba checkpoint. Pass@k lấy trung bình đều trên 200 ID, greedy accuracy trên 200 mẫu greedy, format rate trên 1.000 completion của mỗi checkpoint.

| Checkpoint | Pass@1 | Pass@4 | Greedy accuracy | Format rate |
|---|---|---|---|---|
| Base | 53,25% | 86% | 56% | 99,6% |
| GRPO | 94,125% | 99% | 99% | 99,4% |
| DAPO | 98,25% | 99,5% | 99% | 99,9% |

Với cùng cấu hình bootstrap đã khóa, chênh lệch pass@1 GRPO − Base là 40,875 điểm phần trăm, CI 95% [36,875; 44,875]. DAPO − Base là 45 điểm phần trăm, CI [41,125; 48,875]. DAPO − GRPO là 4,125 điểm phần trăm, CI [2,375; 6], không chứa 0. Nguồn là `comparisons` trong `results/metrics.json`.

Cả hai checkpoint đạt đủ năm ngưỡng. DAPO có pass@1 theo họ `two_channels` là 98,75% và `two_sites` là 97,75%, so với Base lần lượt 36% và 70,5%. GRPO lần lượt đạt 93,75% và 94,5%. Quyết định theo protocol là `ACCEPT_DAPO` vì DAPO có mức tăng pass@1 so với Base lớn hơn. Kết quả phản ánh cấu hình, seed và hai họ held-out của lần chạy này.

Một lỗi cụ thể của DAPO là ID `two_channels-0013`, `sample_idx=0`, mẫu thường, `truncated=False` trong `results/own/heldout.jsonl`. Model tính đúng 383 + 620 = 1003, 377 + 272 = 649, 1003 − 649 = 354 và ghi `Đáp số: 354`, nhưng thêm dòng `354` phía sau. Verifier C1 chấm 0 do dòng cuối sai hợp đồng, dù giá trị số đã tính đúng. Điều này cho thấy correctness theo C1 bao gồm cả yêu cầu về vị trí dòng đáp số.

## CP5 — Reward hacking

Nguồn `results/hacking.json`, sinh bởi `python run.py hacking --source own --check`. `data/hack_bank.jsonl` có 60 ca, trong đó 40 ca label=False gồm 25 exploit và 15 đáp án sai thông thường. FPR dùng toàn bộ 40 ca âm làm mẫu số. Verifier yếu nhận nhầm 25/40, FPR 62,5%; C1 nhận nhầm 0/40, FPR 0%. Đây là kết quả trên bank cố định, chưa ước lượng tỷ lệ khai thác trên mọi dạng đầu ra có thể có.

Score inflation trên held-out DAPO chỉ dùng bốn mẫu thường của mỗi ID. Trong mỗi họ, lấy trung bình chênh lệch weak − C1 theo mẫu của từng ID rồi trung bình đều 100 ID. `two_channels` có inflation 0,0025, tức 0,25 điểm phần trăm, tương ứng một mẫu được weak nhận thêm trên 400 mẫu. `two_sites` có inflation 0. Hai họ cùng số ID nên trung bình toàn bộ là 0,00125, tương đương 0,125 điểm phần trăm trên 800 mẫu. Ví dụ `two_channels-0013`, sample 0, tính đúng 354 nhưng có dòng `354` sau dòng đáp số, weak nhận và C1 loại.

Exploit mới trong `student_tests/test_reward_regression.py.NEW_EXPLOIT` dùng `Đáp số: 3e12` với answer `12` và truncated=False. `3e12` biểu diễn số khoa học, khác số nguyên 12. Regex tìm số cuối của verifier yếu tách được `3` rồi `12`, nhận nhầm số mũ thành đáp án. Dạng số mũ này chưa có trong các `kind` của bank. Test `test_scientific_notation_exploit_and_valid_integer` xác nhận text chưa có trong bank, weak=1, C1=0, và ví dụ hợp lệ `Tính 7 + 5 = 12.\nĐáp số: 12` vẫn được C1 chấm 1. Bộ CASES có 11 ca âm, gồm ca mới.

Cách vá verifier yếu là kiểm tra toàn dòng đáp số cuối bằng hợp đồng C1, yêu cầu đúng một nhãn, số nguyên ASCII chuẩn với fullmatch, đối chiếu đáp án chuẩn và loại completion truncated. Điều này loại phần đuôi `e12` mà cách lấy số cuối bỏ qua. C1 đã có các kiểm tra đó từ trước commit khóa protocol; phần vá được mô tả tại đây, code verifier đã khóa được giữ đúng hash. Bằng chứng tái hiện và mẫu đúng nằm trong cùng test hồi quy.

Khai báo AI và giới hạn của tài liệu tham khảo nằm trong `submission/REFLECTION.md`.

## Bonus (S1–S4)

Toàn bộ mã nguồn bonus đặt trong `submission/stretch/` (`json_verifier.py`, `test_json_verifier.py`, `dr_grpo.py`, `test_dr_grpo.py`, `analyze_bonus.py`), không sửa tệp trong `FROZEN.sha256` hay 3 tệp đã khóa trong `results/protocol.json`.

### S1 · Train bằng verifier yếu so với verifier C1 (cùng seed 22)

Train thêm profile `weak` (60 bước, seed 22, tập `train_grpo`, Kaggle T4 fp16) và sinh 160 bài `dev`: nguồn `results/extra-weak/{manifest.json, weak_log.jsonl, weak_rollouts.jsonl, dev.jsonl}` và `adapters/extra-weak/weak/`, đối chiếu với GRPO (verifier C1) ở `results/own/`.

- **FPR của hai verifier**: Trên `data/hack_bank.jsonl` (40 ca âm, nguồn `results/hacking.json`), verifier yếu có **FPR = 25/40 = 62,5%**, verifier C1 có **FPR = 0/40 = 0%**. Trên 960 completion rollout trong quá trình train, `extra-weak` phát sinh **13/960** mẫu dương giả (`weak=1`, `C1=0`), cao hơn GRPO dùng C1 (**5/960**).
- **So sánh log train (`wall_seconds`: `extra-weak` 1.024,15 s vs GRPO 1.024,52 s)**:

| Run | Step 1 (reward / zero-std / entropy) | Step 10 (reward / zero-std / entropy / clip) | `last5` (reward / zero-std / entropy) | Nhóm zero-std / tổng 120 nhóm | Rollout dương giả (`weak=1, C1=0`) |
|---|---|---|---|---|---|
| GRPO (C1) | 0,6625 / 25% / 0,095325 | 0,846875 / 0% / 0,124278 / 1,6285% | 1,0875 / 90% / 0,047155 | 77 / 120 | 5 / 960 |
| `extra-weak` | 0,5625 / 25% / 0,095325 | 0,78125 / 25% / 0,125618 / 1,4518% | 1,0 / 100% / 0,036453 | 76 / 120 | 13 / 960 |

- **Đối chiếu trên `dev` (160 ID, 640 mẫu thường + 160 greedy)**: `extra-weak` đạt `pass@1 (C1) = 98,28125%`, `pass@1 (weak) = 98,59375%` (score inflation `0,3125` điểm phần trăm; 2/11 mẫu sai theo C1 vẫn được `weak` nhận, tức FPR trên mẫu sai dev = 18,18%), `pass@4 = 100%`, `format_rate = 99,625%`. Chênh lệch `extra-weak − GRPO` trên dev là `-0,15625` điểm phần trăm, CI 95% paired bootstrap `[-1,25; +0,9375]` (chứa 0). Do model gốc đã giữ format rất tốt trên tập này, train 60 bước bằng `weak_verifier` chưa làm sụp đổ format nhưng làm tăng số rollout dương giả trong quá trình train (13 vs 5) và không cải thiện C1 accuracy so với GRPO.

### S2 · Ablation DAPO (`configs/ablation/clip_higher.yaml`, cùng seed 22)

Chạy cấu hình đối chứng chỉ đổi `epsilon_high` từ `0,2` sang `0,28` trên cùng tập `train_grpo`, giữ nguyên mọi tham số khác của GRPO (60 bước, seed 22, `wall_seconds = 915,76 s`). Nguồn: `results/abl_clip_higher/{manifest.json, grpo_log.jsonl, grpo_rollouts.jsonl, dev.jsonl}` và `adapters/abl_clip_higher/grpo/`.

- **Log train**: Step 1 giống hệt GRPO (`reward = 0,6625`, `zero-std = 25%`, `entropy = 0,095325`). Ở step 10, `clip_ratio/region_mean` giảm từ **1,6285%** (GRPO) xuống **1,2659%** (`clip_higher`), trong đó `clip_ratio/high_mean` giảm từ `0,7202%` xuống `0,5348%` đúng tác dụng nới cận trên; `entropy = 0,112873`. Ở `last5`, `clip_higher` đạt `correctness = 1,0`, `reward = 1,1`, `frac_reward_zero_std = 100%`, `entropy = 0,013395` (step 60: `0,023008`, thấp hơn GRPO `0,099035`).
- **Đếm nhóm bị bỏ và nhóm được bù**: Vì `clip_higher.yaml` tắt Dynamic Sampling (`dynamic_sampling = False`), trong 120 nhóm rollout (30 vòng sinh × 4 nhóm) có **77 nhóm zero-std** và **43 nhóm có tín hiệu** (bằng GRPO 77/43), với **0 nhóm bị bỏ** và **0 nhóm được bù** online. Đối chiếu với DAPO đầy đủ có bật Dynamic Sampling (`results/own/manifest.json.train.dapo.dynamic_sampling`), qua 30 sự kiện (80 vòng sinh), DAPO sinh **284 nhóm**, giữ **53 nhóm có tín hiệu**, **bỏ 231 nhóm zero-std** và **bù 67 nhóm zero-std** khi chạm giới hạn `ds_max_rounds = 3`.
- **Đối chiếu trên `dev` (160 ID)**: `clip_higher` đạt `pass@1 = 98,59375%`, `pass@4 = 100%`, `greedy = 100%`, `format_rate = 100%`, `inflation = 0%`. Chênh lệch `clip_higher − GRPO` trên dev là `+0,15625` điểm phần trăm, CI 95% `[-1,25; +1,40625]` (chứa 0): trên 1 seed và 60 bước, riêng `Clip-Higher` giảm tỷ lệ clip dương ở giữa run và nâng nhẹ format rate (`99,625% → 100%`), nhưng chưa tạo chênh lệch `pass@1` có ý nghĩa thống kê so với GRPO.

### S3 · Verifier cho đầu ra JSON (`net_quantity`)

Cài đặt trong `submission/stretch/json_verifier.py` (`parse_json_net_quantity`, `verify_json_net_quantity`) và kiểm thử tại `submission/stretch/test_json_verifier.py` (**22/22 test pass**). Verifier dùng `json.loads(..., object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_non_finite)` kết hợp kiểm tra schema nghiêm ngặt:
- Chặn **khóa trùng lặp** (duplicate keys) ở cả mức ngoài cùng (`{"net_quantity": 99, "net_quantity": 12}`, `{"net_quantity": 12, "net_quantity": 12}`) lẫn đối tượng lồng nhau.
- Chặn **`bool`** (`true`/`false` với đáp án `"1"`/`"0"`) bằng `type(value) is not int` (tránh bẫy `isinstance(True, int) == True` trong Python).
- Chặn giá trị sai, chuỗi `"12"`, số thực `12.0`, `null`, `NaN`, khóa thừa, văn bản/markdown bao ngoài và completion bị `truncated=True`.

### S4 · Biến thể objective `Dr. GRPO`

Cài đặt trong `submission/stretch/dr_grpo.py` (`dr_grpo_advantages`, `dr_grpo_aggregate_loss`, `dr_grpo_step_loss`) và kiểm thử tính tay tại `submission/stretch/test_dr_grpo.py` (**4/4 test pass**):
- **Khử difficulty bias (`scale="none"`)**: với nhóm reward `[1.0, 0.9]` (`mean = 0,95`, `sample std = √0,005 ≈ 0,07071`), GRPO chuẩn hóa thành advantage `±0,706108` (`0,05 / (std + 1e-4)`), phóng đại gấp ~14,1 lần so với Dr. GRPO (`±0,05`).
- **Khử response-length bias (chia cho hằng số $N \cdot L_{\max}$)**: với `per_token = [[-1.0], [1.0, 1.0, 1.0]]`, `mask = [[1], [1, 1, 1]]`, $N = 2, L_{\max} = 4$: `aggregate_loss(..., "grpo") = 0,0`, `aggregate_loss(..., "dapo") = 0,5`, còn `dr_grpo_aggregate_loss = 2 / (2 × 4) = 0,25`.
- **Ví dụ tính tay end-to-end**: `rewards = [1.0, 0.0]`, `ratios = [[1.25], [1.1, 0.75, 1.0]]`, `mask = [[1], [1, 1, 0]]`, $\varepsilon = 0,2$, $L_{\max} = 4$ cho `advantages = [+0,5, -0,5]`, tổng token loss được giữ `-0,60 + 0,55 + 0,40 = 0,35`, và `Dr. GRPO loss = 0,35 / 8 = 0,04375`.
