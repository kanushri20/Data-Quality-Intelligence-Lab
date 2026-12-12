# Running and deploying the dashboard

This guide is written for people who have not deployed an app before. Each option is independent: pick one.

| If you want to... | Go to |
|---|---|
| Use it on your own computer | [1. Run it locally](#1-run-it-locally) |
| Share a free link with anyone | [2. Streamlit Community Cloud](#2-streamlit-community-cloud-free-easiest) |
| Run it on any server or cloud | [3. Docker](#3-docker-any-server-or-cloud) |
| Host it on Render | [4. Render](#4-render) |
| Fix a problem | [Troubleshooting](#troubleshooting) |

---

## 1. Run it locally

1. Install **Python 3.10 or newer** from [python.org](https://www.python.org/downloads/).
2. Open a terminal **in the project folder** (the one containing `app/` and `requirements.txt`).
3. Create an environment and install the dependencies:

   **Mac / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

   **Windows (PowerShell)**
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. Start the app:
   ```bash
   streamlit run app/dashboard.py
   ```
5. Open **http://localhost:8501** in your browser. Press `Ctrl + C` in the terminal to stop.

Next time, you only need to activate the environment (step 3, second line) and run step 4.

---

## 2. Streamlit Community Cloud (free, easiest)

Streamlit Community Cloud hosts Streamlit apps for free straight from a GitHub repository.

1. **Put the project on GitHub.** Create a repository and push this folder to it. The `.gitignore` already keeps virtual environments and cached data out.
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub** (or the private option if your repository is private).
4. Fill in:
   - **Repository:** your repository
   - **Branch:** `main` (or the branch you use)
   - **Main file path:** `app/dashboard.py`
5. Open **Advanced settings** and choose **Python 3.13**.
6. Click **Deploy**. The first start takes a few minutes while it installs `requirements.txt`.

You get a link such as `https://your-app-name.streamlit.app`.

**Control who can see it:** open the app's menu → **Settings** → **Sharing**, and choose who may view it. Keep the app private if your data is sensitive.

**Good to know:** the free tier has limited memory and CPU. Keep uploads moderate and use the "Rows used" setting in *Run & compare*.

---

## 3. Docker (any server or cloud)

Docker packages the app with its exact Python environment, so it runs the same everywhere.

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Mac, Windows) or Docker Engine (Linux).
2. From the project folder, build the image (the first build takes a few minutes):
   ```bash
   docker build -t dqil .
   ```
3. Run it:
   ```bash
   docker run --rm -p 8501:8501 dqil
   ```
4. Open **http://localhost:8501**.

To run on a server, copy the image to it (or push it to a registry such as Docker Hub or GitHub Container Registry) and run the same `docker run` command. Put a reverse proxy with HTTPS in front (for example Caddy, nginx or your cloud's load balancer) before sharing it on the internet.

The container listens on the port in the `PORT` environment variable (default `8501`), and exposes a health check at `/_stcore/health`.

---

## 4. Render

[Render](https://render.com) runs Docker containers or Procfile apps. The Docker route is the most predictable.

1. Push the project to GitHub.
2. On Render, click **New** → **Web Service** and connect the repository.
3. Set **Runtime** to **Docker**. Render finds the `Dockerfile` automatically.
4. Set **Health Check Path** to `/_stcore/health`.
5. Choose an instance size with at least 1 GB of memory and deploy.

Render supplies the `PORT` variable, and the Dockerfile uses it automatically.

*Procfile hosts:* any platform that reads a `Procfile` can run the app with the single line it contains (`streamlit run app/dashboard.py --server.address=0.0.0.0 --server.port=$PORT`).

---

## Configuration

All server and theme settings live in `.streamlit/config.toml`. The ones you may change:

| Setting | Default | What it does |
|---|---|---|
| `server.maxUploadSize` | `50` | Largest file that can be uploaded, in MB. Keep it equal to `MAX_UPLOAD_MB` in `src/dqil/ingestion/validate.py`. |
| `theme.primaryColor` | `#4F46E5` | Brand colour used for buttons and highlights. |
| `browser.gatherUsageStats` | `false` | Streamlit usage statistics are off. |

Settings are read from the folder where the app starts, so always start it from the project folder.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'dqil'` | You are not in the project folder, or you skipped the install. The app adds `src/` to the path itself, so starting it from the project folder is enough. |
| `ModuleNotFoundError: No module named 'streamlit'` | The environment is not active. Run `source .venv/bin/activate` (Mac/Linux) or `.venv\Scripts\activate` (Windows), then retry. |
| "Port 8501 is already in use" | Another copy is running. Stop it, or use another port: `streamlit run app/dashboard.py --server.port 8502`. |
| `XGBoost ... libgomp.so.1: cannot open shared object file` (Linux) | Install the OpenMP runtime: `sudo apt-get install libgomp1`. The Docker image already includes it. |
| "The file is ... MB, above the 50 MB limit" | Upload a smaller sample, or raise `server.maxUploadSize` in `.streamlit/config.toml`. |
| The app feels slow | Use fewer repeats or a smaller "Rows used" in *Run & compare*. The first load of a large file is slow; later clicks are cached. |
| The Statistics page takes a while | Only metrics other than F1 for the shipped study need computing. The result is cached after the first run. |
| The app still shows old code after an update | Restart the app. The production config turns off automatic reloading (`fileWatcherType = "none"`). |

---

## Security and privacy

- Uploaded files are read into memory **for the session only**. They are not saved to disk by the dashboard, but they **do** go to whichever computer runs the app. Think about that before you deploy publicly.
- **Do not upload personal or confidential data to a public deployment.** Use a private deployment, or run the app on your own machine.
- Keep the app private where your host allows it (see Streamlit Community Cloud sharing above, or your platform's access controls).
