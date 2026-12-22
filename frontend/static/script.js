const $ = id => document.getElementById(id);
const TYPES = ["image/jpeg", "image/png", "image/webp"];
let image = null;
let version = 0; // ignores a response that arrives after the image changed

function choose(file) {
  if (!file) return;
  version++;
  image = null;
  $("result").hidden = true;
  $("error").textContent = !TYPES.includes(file.type) ? "الصورة لازم تكون JPEG أو PNG أو WEBP"
    : file.size > 10 * 1024 * 1024 ? "الصورة أكبر من 10MB" : "";
  const ok = !$("error").textContent;
  if (ok) {
    image = file;
    URL.revokeObjectURL($("preview").src);
    $("preview").src = URL.createObjectURL(file);
  }
  $("preview").hidden = !ok;
  $("hint").hidden = ok;
  $("go").disabled = !ok;
}

$("file").onchange = () => choose($("file").files[0]);

const lens = $("lens");
lens.ondragover = e => { e.preventDefault(); lens.classList.add("over"); };
lens.ondragleave = () => lens.classList.remove("over");
lens.ondrop = e => {
  e.preventDefault();
  lens.classList.remove("over");
  choose(e.dataTransfer.files[0]);
};

$("custom").onchange = () => {
  $("options").hidden = $("options").disabled = !$("custom").checked;
};

$("form").onsubmit = async e => {
  e.preventDefault();
  const sent = version;
  const custom = $("custom").checked;
  const body = new FormData();
  body.append("file", image);
  if (custom) {
    body.append("model_path", $("path").value);
    body.append("threshold", $("threshold").value);
  }
  $("go").disabled = true;
  $("go").textContent = "بيحلّل…";
  $("error").textContent = "";
  $("result").hidden = true;
  try {
    const res = await fetch(custom ? "/predict/custom" : "/predict", { method: "POST", body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      // FastAPI sends a string, or a list for 422 errors
      const d = data.detail;
      throw new Error(Array.isArray(d) ? d.map(x => x.msg).join(", ") : d || `Error ${res.status}`);
    }
    if (sent !== version) return;
    const bad = data.label === "Malignant";
    $("label").textContent = bad ? "اشتباه إنها خبيثة" : "الموديل صنّفها حميدة";
    $("label").style.color = bad ? "var(--bad)" : "var(--ok)";
    $("dot").style.left = data.malignant_probability * 100 + "%";
    $("cut").style.left = data.threshold * 100 + "%";
    $("detail").textContent = `احتمال الخبيث ${(data.malignant_probability * 100).toFixed(1)}% وحد القرار ${(data.threshold * 100).toFixed(1)}% (${data.model})`;
    $("result").hidden = false;
  } catch (err) {
    if (sent === version) {
      $("error").textContent = err instanceof TypeError ? "مش قادر أوصل للسيرفر، اتأكد إنه شغال" : err.message;
    }
  } finally {
    $("go").disabled = !image;
    $("go").textContent = "حلّل الصورة";
  }
};

fetch("/api/health")
  .then(r => r.ok ? r.json() : Promise.reject())
  .then(d => $("server").textContent = `الموديل الحالي: ${d.default_model}`)
  .catch(() => {});
