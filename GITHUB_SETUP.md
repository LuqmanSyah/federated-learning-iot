# Panduan Membuat Repository GitHub

## Langkah 1: Buat Repository di GitHub

1. Buka https://github.com/new
2. Isi informasi repository:
   - **Repository name**: `federated-learning-iot`
   - **Description**: `Efficient Federated Learning algorithm for IoT environments with local training, global aggregation, and network optimization`
   - **Visibility**: Public atau Private (sesuai kebutuhan)
   - **JANGAN** centang "Add a README file" (sudah ada)
   - **JANGAN** centang "Add .gitignore" (sudah ada)
3. Klik **Create repository**

## Langkah 2: Push ke GitHub

Setelah repository dibuat, jalankan perintah berikut di terminal:

```powershell
# Ganti USERNAME dengan username GitHub Anda
git remote add origin https://github.com/USERNAME/federated-learning-iot.git
git branch -M main
git push -u origin main
```

Atau jika menggunakan SSH:

```powershell
git remote add origin git@github.com:USERNAME/federated-learning-iot.git
git branch -M main
git push -u origin main
```

## Langkah 3: Verifikasi

Buka `https://github.com/USERNAME/federated-learning-iot` untuk melihat repository Anda.

---

## Alternatif: Install GitHub CLI

Jika ingin menggunakan GitHub CLI:

```powershell
# Install via winget
winget install GitHub.cli

# Login
gh auth login

# Buat repository
gh repo create federated-learning-iot --public --source=. --remote=origin --push
```
