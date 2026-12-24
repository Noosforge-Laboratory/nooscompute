# NoosCompute

[English](README.md) · **Tiếng Việt**

Trình điều khiển GPU chạy ngay trên máy bạn: kết nối Colab có kiểm chứng, số liệu thật, và các tác vụ
huấn luyện phân tán gửi từ JupyterLab.

![Trang GPUs của NoosCompute](docs/images/gpus.jpg)

| Jupyter | System Map |
|---|---|
| ![Trang Jupyter](docs/images/jupyter.jpg) | ![Trang System Map](docs/images/system-map.jpg) |

Ảnh chụp từ bản cài mới, chưa kết nối GPU nào.

## Cài đặt

Chạy được trên Linux và Windows. Trước tiên cài Git, [Node.js](https://nodejs.org) 22+,
[uv](https://docs.astral.sh/uv/) và [Rust](https://rustup.rs) kèm trình biên dịch C.
**[Hướng dẫn cài đặt và sử dụng](docs/install.vi.md)** có sẵn lệnh cho từng hệ điều hành.

Linux:

    git clone https://github.com/Noosforge-Laboratory/nooscompute && cd nooscompute
    scripts/setup.sh
    noos                                  # khởi động mọi thứ và mở dashboard

Windows (PowerShell):

    git clone https://github.com/Noosforge-Laboratory/nooscompute; cd nooscompute
    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
    noos                                  # khởi động mọi thứ và mở dashboard

Để chạy tác vụ hai GPU, đăng nhập Kaggle một lần: `.venv-kaggle/bin/kaggle auth login`
(Windows: `.venv-kaggle\Scripts\kaggle auth login`). Để dùng SDK trong môi trường Jupyter riêng:
`uv pip install --python ĐƯỜNG_DẪN_PYTHON ./python`.

`noos` là lệnh duy nhất cần nhớ: `noos chat` trò chuyện với mô hình trong terminal, `noos status` xem
những gì đang chạy, `noos stop` dừng tất cả và giải phóng GPU, `noos help` liệt kê các lệnh còn lại.
Chương trình chạy nền nên bạn có thể đóng terminal.

## Huấn luyện trên hai GPU

    from nooscompute import Compute
    compute = Compute().connect()
    job = compute.submit("examples/train_ddp.py", strategy="ddp", data_parallel=2, mixed_precision="fp16")
    job.start()
    job.metrics(); job.gpu_usage(); job.logs()
    job.wait(); job.download("model.pt")

Dữ liệu lớn nên để trong Kaggle dataset: `datasets=["owner/name"]`. Chạy tiếp một lần huấn luyện cũ
bằng `resume_from=old_job`.

### Mô hình quá lớn cho một GPU

    compute.submit("examples/train_gpt.py", strategy="fsdp", mixed_precision="fp16")
    compute.submit("examples/train_gpt.py", strategy="pipeline", mixed_precision="fp16")

| Chiến lược | Mỗi GPU giữ gì | Cần gì |
|---|---|---|
| `ddp` | toàn bộ mô hình, dữ liệu riêng | mô hình vừa một GPU |
| `fsdp` | một phần của mọi lớp | các lớp nằm trong `nn.ModuleList`, hoặc `prepare(model, layers=[...])` |
| `pipeline` | một số lớp | các module chạy nối tiếp nhau |
| `hybrid` | một số lớp, trong nhiều pipeline với dữ liệu khác nhau | ít nhất 4 GPU |

Với pipeline và hybrid, liệt kê module theo thứ tự chạy (không cần với `nn.Sequential`):

    model = ctx.prepare(model, sequence=[model.embed, *model.blocks, model.head])
    loss = ctx.train_step(model, optimizer, inputs, targets, loss_fn)

`train_step` dùng được với mọi chiến lược. Giới hạn của pipeline: một tensor đầu vào và một tensor đích,
mọi batch cùng kích thước, các module không dùng chung trọng số, và không đánh giá trong lúc huấn luyện.

Checkpoint chứa toàn bộ mô hình và optimizer: rank 0 cần từng ấy RAM, và ổ đĩa cần chỗ tạm cho ba bản.
Các tác vụ có thể chạy tiếp checkpoint của nhau dù khác chiến lược.

### Notebook trên máy bạn, cell chạy trên GPU của Kaggle

    noos-jupyter ~/my-notebooks

Lệnh này kết nối Kaggle, mở JupyterLab trên máy bạn (127.0.0.1:8890) và in URL cùng token. Trên Kaggle,
hãy mở phiên GPU rồi sao chép "VSCode Compatible URL" tại Run > Kaggle Jupyter Server. URL được lưu trong
`~/.config/nooscompute/kaggle-session` (chỉ bạn đọc được), không bao giờ nằm trong notebook.

    %kaggle sync .                                   # đồng bộ thư mục này với Kaggle
    %kaggle run --strategy pipeline train_gpt.py     # huấn luyện trên cả hai GPU
    %lm load Qwen/Qwen2.5-Coder-7B-Instruct          # cần bật Internet trong phiên Kaggle

Không có gì được gửi đi cho tới khi bạn đồng bộ. File ẩn, notebook, môi trường ảo và file có tên giống
khoá hay mật khẩu không bao giờ được gửi. Với tác vụ dài, hãy dùng `compute.submit(...)`: Kaggle kết thúc
phiên tương tác sau 20 phút không hoạt động hoặc 12 giờ.

### Trên dashboard

- **Jupyter**: mở JupyterLab, lấy link và token, xem những gì đã lưu, đổi GPU.
- **GPUs**: mọi GPU bạn có (Kaggle, Colab, máy này, máy thuê) kèm biểu đồ trực tiếp.
- **Connect**: dán link Kaggle, xem GPU của phiên, bật và tắt Ollama, JupyterLab.
- **Chat**: chọn mô hình và trò chuyện; Ollama tự chạy và tự tải mô hình.
- **System Map**: cái gì đang nối với cái gì; chỉ hiện những thứ đã phản hồi.

NoosCompute chỉ dùng một phiên Kaggle và không đổi tài khoản để lách giới hạn sử dụng.

### Đổi GPU mà không mất notebook

Sau mỗi cell, kernel "NoosCompute GPU" lưu biến, mô hình và optimizer vào
`~/.local/share/nooscompute/sessions`. Khi bạn đổi GPU hoặc phiên kết thúc, chúng được khôi phục và chạy
tiếp từ sau cell cuối cùng đã xong.

    %noos save          # lưu ngay
    %noos restore       # nạp lại lần lưu gần nhất
    %noos skip big_df   # không lưu biến này

### Máy thuê qua SSH

Ở trang GPUs, chọn **Add rented machine** rồi nhập địa chỉ, người dùng và file khoá riêng. Lần kết nối đầu
sẽ hiện fingerprint để bạn xác nhận; nếu sau này fingerprint đổi, NoosCompute từ chối kết nối. NoosCompute
không tắt được máy thuê, nên hãy tắt ở nhà cung cấp để ngừng tính tiền.

### Ollama trên máy bạn, mô hình trên GPU của Kaggle

    noos-ollama                  # qwen3.6:35b; hoặc mô hình khác: noos-ollama qwen3-coder:30b
    ollama run qwen3.6:35b       # ở terminal khác

### Một GPU trên Colab

    compute.submit("train.py", provider="colab", mixed_precision="fp16")

Hãy tạo hoặc đồng bộ runtime ở trang Colab Runtimes trước. Google có thể kết thúc runtime miễn phí bất cứ
lúc nào, nên checkpoint được sao chép về máy bạn trong lúc huấn luyện.

Trong **Training Jobs**, chọn tác vụ Colab bị lỗi để xem bước huấn luyện, dung lượng và thời điểm
lưu checkpoint còn nguyên vẹn gần nhất trên máy. Nếu cần, kết nối runtime phù hợp ở **Colab Runtimes**,
sau đó quay lại, chọn **Resume Training** và xác nhận thiết bị. NoosCompute sẽ tạo tác vụ mới với
mã nguồn, các file và tham số ban đầu. Nếu bản mới nhất sai mã SHA-256, ứng dụng sẽ thử bản trước đó.

Script cần gọi `ctx.save_checkpoint` và `ctx.load_checkpoint` như trong `examples/train_ddp.py`.
Các bước sau lần lưu gần nhất trên máy có thể phải chạy lại. Để đổi mã nguồn hoặc cấu hình,
hãy gửi tác vụ mới qua SDK với `resume_from=old_job`.

## Những gì đang chạy được

| | Trạng thái |
|---|---|
| Hồ sơ tài khoản Colab, đồng bộ, kết nối có kiểm chứng, số liệu | đã có |
| DDP, FSDP và pipeline trên Kaggle 2x T4 | đã có |
| Hybrid | đã có; mới chạy thử bằng tiến trình CPU vì cần 4 GPU |
| Kernel JupyterLab trên phiên Kaggle, đồng bộ file, chat | đã có (dùng tính năng Kaggle còn thử nghiệm) |
| Tác vụ một GPU trên runtime Colab | đã có |
| Đổi GPU mà giữ biến và mô hình | đã có; đã thử từ 2x T4 trên Kaggle về máy này |
| Cell notebook trên runtime Colab | đã có; mới thử với máy chủ giả lập |
| Cell notebook trên máy thuê qua SSH | đã có; mới thử với máy chủ SSH trên máy này |
| Mọi chiến lược bằng tiến trình CPU | đã có, để kiểm thử |
| Tác vụ huấn luyện (`compute.submit`) trên máy SSH | chưa có; sẽ báo lỗi |

## Quy tắc của bộ điều phối

- Điều khoản Colab cấm dùng tài khoản của người khác, và FAQ cấm dùng nhiều tài khoản để lách giới hạn.
  Một tác vụ không bao giờ ghép nhiều tài khoản Colab, và mỗi lúc chỉ một tài khoản cấp GPU.
- Runtime Colab không tham gia tác vụ nhiều worker.
- Việc theo dõi tạm dừng sau 15 phút không hoạt động, nên không làm mất tác dụng giới hạn chờ của Colab.
- VRAM tổng là tổng của các thiết bị riêng lẻ, không phải một vùng nhớ chung.

Thông tin đăng nhập Google nằm trong keyring của hệ thống. API chỉ nghe ở 127.0.0.1 và cần token trong
`~/.config/nooscompute/token`. `scripts/test.sh` chạy toàn bộ test.

## Giấy phép

[Apache-2.0](LICENSE). Xem [hướng dẫn đóng góp](https://github.com/Noosforge-Laboratory/.github/blob/main/CONTRIBUTING.vi.md).
