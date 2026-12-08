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

Kết quả và quyết định held-out đang CHƯA ĐO vì cần commit khóa protocol trước khi sinh completion. CI phản ánh việc lấy mẫu lại ID trong các họ đã quan sát, chưa bao quát biến thiên giữa các seed train hoặc mọi họ bài mới. Hai profile khác nhau về dữ liệu, clip, loss, mask, reward và sampling, nên phép so sánh này chưa xác định tác động riêng của từng thành phần.
