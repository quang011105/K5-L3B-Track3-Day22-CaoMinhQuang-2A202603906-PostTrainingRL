# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem phần CP4 bên dưới. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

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
