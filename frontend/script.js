// Backend API base URL — override via window.API_BASE_URL if needed
// (e.g. injected by docker-compose / deployment environment)
const API_BASE_URL = window.API_BASE_URL || "http://localhost:5000";

const nameInput = document.getElementById("patientName");
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("eyeImage");
const preview = document.getElementById("preview");
const analyzeBtn = document.getElementById("analyzeBtn");
const resultBox = document.getElementById("result");

let selectedFile = null;

dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.style.borderColor = "#6fbf73";
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  handleFile(e.dataTransfer.files[0]);
});

fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));
nameInput.addEventListener("input", updateButtonState);

function handleFile(file) {
  if (!file) return;
  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  updateButtonState();
}

function updateButtonState() {
  analyzeBtn.disabled = !(selectedFile && nameInput.value.trim());
}

analyzeBtn.addEventListener("click", async () => {
  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Analyzing...";

  const formData = new FormData();
  formData.append("patient_name", nameInput.value.trim());
  formData.append("eye_image", selectedFile);

  try {
    const res = await fetch(`${API_BASE_URL}/api/analyze`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Analysis failed");
    }

    renderResult(data);
  } catch (err) {
    resultBox.hidden = false;
    resultBox.innerHTML = `<p style="color:#ff8080">Error: ${err.message}</p>`;
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analyze Hemoglobin";
  }
});

function renderResult(data) {
  resultBox.hidden = false;
  resultBox.innerHTML = `
    <h3>Analysis Results for ${data.patient_name}</h3>
    <p><strong>Predicted Hemoglobin:</strong> ${data.predicted_hemoglobin_g_dl} g/dL</p>
    <p><span class="badge">${data.condition_status}</span></p>
    <p><strong>Precautions:</strong></p>
    <ul>${data.precautions.map((p) => `<li>${p}</li>`).join("")}</ul>
    <p><strong>Prescription:</strong> ${data.prescription}</p>
  `;
}
