<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Noosforge-Laboratory/.github/main/profile/assets/logo-dark.png">
  <img src="https://raw.githubusercontent.com/Noosforge-Laboratory/.github/main/profile/assets/logo-light.png" alt="Noosforge" width="96">
</picture>

<h1>NoosCompute</h1>

<p><b>Trình điều khiển GPU chạy ngay trên máy bạn</b></p>

<p>Kết nối Colab có kiểm chứng, số liệu thật, và các tác vụ huấn luyện phân tán<br>gửi từ JupyterLab.</p>

<p>
<img src="https://img.shields.io/badge/Rust-controller-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust controller">
<img src="https://img.shields.io/badge/Python-3.10+_SDK-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+ SDK">
<img src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React 19">
<img src="https://img.shields.io/badge/PyTorch-training-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch training">
<img src="https://img.shields.io/badge/Jupyter-kernel-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter kernel">
<img src="https://img.shields.io/badge/Kaggle-2x_T4-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle 2x T4">
<img src="https://img.shields.io/badge/Colab-one_GPU-F9AB00?style=flat-square&logo=googlecolab&logoColor=black" alt="Colab one GPU">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2EAD33?style=flat-square" alt="license Apache-2.0"></a>
</p>

<p>
<a href="#cài-đặt"><b>Cài đặt</b></a> · <a href="#cách-dùng"><b>Cách dùng</b></a> · <a href="#kiến-trúc"><b>Kiến trúc</b></a> · <a href="docs/install.vi.md"><b>Hướng dẫn đầy đủ</b></a> · <a href="#tài-liệu"><b>Tài liệu</b></a> · <a href="README.md"><b>English</b></a>
</p>

</div>

---

> **Trạng thái:** v0.1. Chạy được trên Linux và Windows. Mục [Giới hạn](#giới-hạn) ghi rõ phần nào đã thử trên GPU thật, phần nào mới thử với máy chủ giả lập.

> **Tác giả:** Nguyễn Huỳnh Đăng Nhựt ([@nhdnhut](https://github.com/nhdnhut)) · [@BlackMatter-egne](https://github.com/BlackMatter-egne)

> **Vì sao làm**
>
> Người học thường có GPU ở nhiều nơi: Kaggle, Colab, máy của mình, máy thuê. Mỗi nơi một cách kết nối, một giới hạn riêng, và phiên có thể kết thúc giữa chừng. NoosCompute gom chúng vào một chỗ, và chỉ hiện những gì đã phản hồi thật.

![Một tác vụ huấn luyện đã xong, kèm loss, tốc độ và thời gian mỗi bước](docs/images/training.jpg)

| GPUs | Jupyter | System Map |
|---|---|---|
| ![Trang GPUs](docs/images/gpus.jpg) | ![Trang Jupyter](docs/images/jupyter.jpg) | ![Trang System Map](docs/images/system-map.jpg) |

Ảnh chụp từ ứng dụng thật trên laptop không có GPU NVIDIA. Tác vụ trong ảnh chạy bằng CPU; Kaggle và Colab chưa kết nối.

## Tính năng

| Phần | Làm được gì |
|---|---|
| **GPUs** | Mọi GPU bạn có, kèm biểu đồ trực tiếp; chọn nơi chạy cell của notebook |
| **Huấn luyện** | DDP, FSDP, pipeline và hybrid, gửi bằng `compute.submit` |
| **Jupyter** | Notebook ở máy bạn, cell chạy trên GPU của Kaggle |
| **Đổi GPU** | Biến, mô hình và optimizer được lưu rồi khôi phục ở nơi mới |
| **Chạy tiếp** | Checkpoint được sao chép về máy bạn và kiểm tra SHA-256 |
| **Mô hình ngôn ngữ** | Ollama và chat, mô hình chạy trên GPU của Kaggle |
| **System Map** | Cái gì đang nối với cái gì |

## Kiến trúc

```mermaid
flowchart LR
  dash["Dashboard<br/>React"] --> ctl
  sdk["Python SDK<br/>JupyterLab"] --> ctl["Bộ điều khiển<br/>Rust · 127.0.0.1"]
  ctl --> db[("SQLite")]
  ctl -- "phiên Jupyter, tác vụ" --> kaggle["Kaggle"]
  ctl -- "CLI chính thức của Google" --> colab["Google Colab"]
  ctl -- "SSH" --> ssh["Máy thuê"]
  ctl --> local["GPU hoặc CPU của máy này"]
```

| Lớp | Cách làm |
|---|---|
| Dashboard | React 19, TypeScript, Vite, Tailwind CSS |
| Bộ điều khiển | Rust, axum, chỉ nghe ở 127.0.0.1 và cần token |
| SDK và kernel | Python 3.10 trở lên |
| Cầu nối | Python, dùng thư viện chính thức của Google Colab và Kaggle |
| Lưu trữ | SQLite; đăng nhập Google nằm trong keyring của hệ thống |

## Cài đặt

Chạy được trên Linux và Windows. Trước tiên cài Git, [Node.js](https://nodejs.org) 22+,
[uv](https://docs.astral.sh/uv/) và [Rust](https://rustup.rs) kèm trình biên dịch C.
**[Hướng dẫn cài đặt và sử dụng](docs/install.vi.md)** có sẵn lệnh cho từng hệ điều hành.

Linux:

```sh
git clone https://github.com/Noosforge-Laboratory/nooscompute && cd nooscompute
scripts/setup.sh
noos                                  # khởi động mọi thứ và mở dashboard
```

Windows (PowerShell):

```powershell
git clone https://github.com/Noosforge-Laboratory/nooscompute; cd nooscompute
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
noos                                  # khởi động mọi thứ và mở dashboard
```

Để chạy tác vụ hai GPU, đăng nhập Kaggle một lần: `.venv-kaggle/bin/kaggle auth login`
(Windows: `.venv-kaggle\Scripts\kaggle auth login`). Để dùng SDK trong môi trường Jupyter riêng:
`uv pip install --python ĐƯỜNG_DẪN_PYTHON ./python`.

`noos` là lệnh duy nhất cần nhớ: `noos chat` trò chuyện với mô hình trong terminal, `noos status` xem
những gì đang chạy, `noos stop` dừng tất cả và giải phóng GPU, `noos help` liệt kê các lệnh còn lại.
Chương trình chạy nền nên bạn có thể đóng terminal.

## Cách dùng

### Huấn luyện trên hai GPU

from nooscompute import Compute
```python
compute = Compute().connect()
job = compute.submit("examples/train_ddp.py", strategy="ddp", data_parallel=2, mixed_precision="fp16")
job.start()
job.metrics(); job.gpu_usage(); job.logs()
job.wait(); job.download("model.pt")
```

Dữ liệu lớn nên để trong Kaggle dataset: `datasets=["owner/name"]`. Chạy tiếp một lần huấn luyện cũ
bằng `resume_from=old_job`.

### So sánh các lần chạy

`ctx.log(step, loss, val_accuracy=acc)` ghi thêm được mọi con số. Trong **Training Jobs**, đánh dấu hai đến bốn
tác vụ để xem một chỉ số của tất cả trên cùng một biểu đồ, kèm tham số và giá trị cuối, thấp nhất, cao nhất của
từng lần chạy. Trong notebook: `compute.compare([job1, job2], metric="val_accuracy")`.

### Thử nhiều bộ tham số

```python
sweep = compute.sweep("train.py", {"lr": [1e-3, 3e-3], "width": [256, 1024]}, metric="val_loss", name="first try")
sweep.run()                          # lần lượt từng bộ; at_once=2 để chạy hai bộ cùng lúc
sweep.results()                      # tốt nhất đứng đầu
sweep.best().download("model.pt")
```

Script nhận tham số dạng `--lr 0.001 --width 256`. `runs=10` chỉ thử mười tổ hợp chọn ngẫu nhiên; `mode="max"` dùng
cho chỉ số càng cao càng tốt. Các tuỳ chọn khác giống `compute.submit`. Phải để notebook mở, vì chính nó khởi động
lần chạy kế tiếp. Muốn chạy tiếp sau khi khởi động lại: `compute.open_sweep("first try", metric="val_loss").run()`.
Mỗi lần chạy đều tính vào hạn mức GPU của bạn.

### Mô hình quá lớn cho một GPU

```python
compute.submit("examples/train_gpt.py", strategy="fsdp", mixed_precision="fp16")
compute.submit("examples/train_gpt.py", strategy="pipeline", mixed_precision="fp16")
```

| Chiến lược | Mỗi GPU giữ gì | Cần gì |
|---|---|---|
| `ddp` | toàn bộ mô hình, dữ liệu riêng | mô hình vừa một GPU |
| `fsdp` | một phần của mọi lớp | các lớp nằm trong `nn.ModuleList`, hoặc `prepare(model, layers=[...])` |
| `pipeline` | một số lớp | các module chạy nối tiếp nhau |
| `hybrid` | một số lớp, trong nhiều pipeline với dữ liệu khác nhau | ít nhất 4 GPU |

Với pipeline và hybrid, liệt kê module theo thứ tự chạy (không cần với `nn.Sequential`):

```python
model = ctx.prepare(model, sequence=[model.embed, *model.blocks, model.head])
loss = ctx.train_step(model, optimizer, inputs, targets, loss_fn)
```

`train_step` dùng được với mọi chiến lược. Giới hạn của pipeline: một tensor đầu vào và một tensor đích,
mọi batch cùng kích thước, các module không dùng chung trọng số, và không đánh giá trong lúc huấn luyện.

Checkpoint chứa toàn bộ mô hình và optimizer: rank 0 cần từng ấy RAM, và ổ đĩa cần chỗ tạm cho ba bản.
Các tác vụ có thể chạy tiếp checkpoint của nhau dù khác chiến lược.

### Thông báo

NoosCompute có thể nhắn cho bạn khi một tác vụ thành công hay thất bại. Tính năng này tắt cho đến khi bạn tạo tệp
`~/.config/nooscompute/notify.json`, chỉ mình bạn đọc được (`chmod 600`), gồm một hoặc cả hai mục:

```json
{
  "telegram": {"token": "TOKEN TỪ @BotFather", "chat": 123456789},
  "webhook": {"url": "https://...", "format": "discord"},
  "failures_only": false
}
```

`format` là `slack`, `discord` hoặc `json` (mặc định, kèm id, tên, trạng thái và lỗi của tác vụ). Thử bằng
`noos notify test`; không cần khởi động lại. Tin nhắn có tên tác vụ, thời gian chạy và lỗi nếu thất bại, nên những
thông tin này sẽ rời khỏi máy bạn. Tác vụ bị huỷ thì không báo. Máy này là nơi gửi tin, nên nếu tác vụ Kaggle, Colab
hay SSH kết thúc lúc NoosCompute không chạy, tin sẽ đến sau lần khởi động kế tiếp.

### Notebook trên máy bạn, cell chạy trên GPU của Kaggle

```sh
noos-jupyter ~/my-notebooks
```

Lệnh này kết nối Kaggle, mở JupyterLab trên máy bạn (127.0.0.1:8890) và in URL cùng token. Trên Kaggle,
hãy mở phiên GPU rồi sao chép "VSCode Compatible URL" tại Run > Kaggle Jupyter Server. URL được lưu trong
`~/.config/nooscompute/kaggle-session` (chỉ bạn đọc được), không bao giờ nằm trong notebook.

```python
%kaggle sync .                                   # đồng bộ thư mục này với Kaggle
%kaggle run --strategy pipeline train_gpt.py     # huấn luyện trên cả hai GPU
%lm load Qwen/Qwen2.5-Coder-7B-Instruct          # cần bật Internet trong phiên Kaggle
```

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

```python
%noos save          # lưu ngay
%noos restore       # nạp lại lần lưu gần nhất
%noos skip big_df   # không lưu biến này
```

### Máy thuê qua SSH

Ở trang GPUs, chọn **Add rented machine** rồi nhập địa chỉ, người dùng và file khoá riêng. Lần kết nối đầu
sẽ hiện fingerprint để bạn xác nhận; nếu sau này fingerprint đổi, NoosCompute từ chối kết nối. NoosCompute
không tắt được máy thuê, nên hãy tắt ở nhà cung cấp để ngừng tính tiền.

```python
compute.submit("train.py", provider="ssh", machine="My 2x A100", data_parallel=2, mixed_precision="bf16")
```

Tác vụ huấn luyện dùng được mọi chiến lược, nhiều GPU như máy có, và mỗi lúc một tác vụ trên một máy. Máy thuê
phải chạy Linux và có sẵn PyTorch; không cần Jupyter. Tác vụ vẫn chạy khi máy bạn ngủ hoặc mất mạng, sau đó
NoosCompute theo dõi tiếp. Checkpoint được chép về đây nhiều nhất năm phút một lần, và mọi file được chép về khi
xong, lúc đó bản trên máy thuê (`~/.nooscompute/jobs`) được xoá. Nếu máy thuê dừng trước, hãy chạy tiếp ở nơi khác
bằng `resume_from=old_job`. Chỉ có một máy thì không cần ghi `machine`.

### Ollama trên máy bạn, mô hình trên GPU của Kaggle

```sh
noos-ollama                  # qwen3.6:35b; hoặc mô hình khác: noos-ollama qwen3-coder:30b
ollama run qwen3.6:35b       # ở terminal khác
```

### Một GPU trên Colab

```python
compute.submit("train.py", provider="colab", mixed_precision="fp16")
```

Hãy tạo hoặc đồng bộ runtime ở trang Colab Runtimes trước. Google có thể kết thúc runtime miễn phí bất cứ
lúc nào, nên checkpoint được sao chép về máy bạn trong lúc huấn luyện.

Trong **Training Jobs**, chọn tác vụ Colab bị lỗi để xem bước huấn luyện, dung lượng và thời điểm
lưu checkpoint còn nguyên vẹn gần nhất trên máy. Nếu cần, kết nối runtime phù hợp ở **Colab Runtimes**,
sau đó quay lại, chọn **Resume Training** và xác nhận thiết bị. NoosCompute sẽ tạo tác vụ mới với
mã nguồn, các file và tham số ban đầu. Nếu bản mới nhất sai mã SHA-256, ứng dụng sẽ thử bản trước đó.

Script cần gọi `ctx.save_checkpoint` và `ctx.load_checkpoint` như trong `examples/train_ddp.py`.
Các bước sau lần lưu gần nhất trên máy có thể phải chạy lại. Để đổi mã nguồn hoặc cấu hình,
hãy gửi tác vụ mới qua SDK với `resume_from=old_job`.

## Giới hạn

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
| Tác vụ huấn luyện (`compute.submit`) trên máy thuê qua SSH | đã có; mới thử bằng CPU, với máy chủ SSH trên máy này |

### Quy tắc của bộ điều phối

- Điều khoản Colab cấm dùng tài khoản của người khác, và FAQ cấm dùng nhiều tài khoản để lách giới hạn.
  Một tác vụ không bao giờ ghép nhiều tài khoản Colab, và mỗi lúc chỉ một tài khoản cấp GPU.
- Runtime Colab không tham gia tác vụ nhiều worker.
- Việc theo dõi tạm dừng sau 15 phút không hoạt động, nên không làm mất tác dụng giới hạn chờ của Colab.
- VRAM tổng là tổng của các thiết bị riêng lẻ, không phải một vùng nhớ chung.

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [Hướng dẫn cài đặt và sử dụng](docs/install.vi.md) | Từng bước cho Linux và Windows |
| [examples](examples) | Script huấn luyện mẫu |
| [Nhật ký thay đổi](CHANGELOG.md) | Thay đổi ở từng phiên bản (tiếng Anh) |

## Đóng góp

Đọc [hướng dẫn đóng góp](https://github.com/Noosforge-Laboratory/.github/blob/main/CONTRIBUTING.vi.md).

`scripts/test.sh` chạy toàn bộ test.

## Bảo mật

Thông tin đăng nhập Google nằm trong keyring của hệ thống. API chỉ nghe ở 127.0.0.1 và cần token trong
`~/.config/nooscompute/token`.

Vui lòng không mở issue công khai cho lỗi bảo mật. Đọc [chính sách bảo mật](https://github.com/Noosforge-Laboratory/.github/blob/main/SECURITY.md) (tiếng Anh).

## Giấy phép

[Apache-2.0](LICENSE).

---

<p align="center"><sub>Thực hiện bởi <b><a href="https://github.com/Noosforge-Laboratory">Noosforge</a></b> · <a href="#top">Về đầu trang ↑</a></sub></p>
