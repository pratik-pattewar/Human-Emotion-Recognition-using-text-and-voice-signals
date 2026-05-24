
let mediaRecorder;
let audioChunks = [];
let recordedAudioFile = null;
let recordingStream = null;
let recordingActive = false;

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const recordStatus = document.getElementById("recordStatus");
const audioName = document.getElementById("audioName");
const voiceText = document.getElementById("voiceText");
const voiceResult = document.getElementById("voiceResult");

startBtn.onclick = async () => {
  if (recordingActive) {
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordingStream = stream;
    startWaveform(stream);

    let mimeType = "audio/wav";
    if (!MediaRecorder.isTypeSupported(mimeType)) {
      mimeType = "audio/webm";
    }

    mediaRecorder = new MediaRecorder(stream, { mimeType });
    audioChunks = [];
    recordingActive = true;

    mediaRecorder.ondataavailable = e => {
      if (e.data.size > 0) audioChunks.push(e.data);
    };

    mediaRecorder.onstop = async () => {
      const mimeType = mediaRecorder.mimeType || "audio/webm";
      const extension = mimeType.split("/")[1] || "webm";
      const blob = new Blob(audioChunks, { type: mimeType });
      recordedAudioFile = new File([blob], `recording.${extension}`, { type: mimeType });
      audioName.innerText = recordedAudioFile.name;
      recordStatus.innerText = "Recording captured. Ready for analysis.";

      stopBtn.disabled = true;
      startBtn.disabled = false;
      recordingActive = false;

      if (recordingStream) {
        recordingStream.getTracks().forEach(track => track.stop());
        recordingStream = null;
      }

      await autoAnalyze();
    };

    mediaRecorder.start();
    startBtn.disabled = true;
    stopBtn.disabled = false;
    recordStatus.innerText = "Recording... speak now, then press Stop.";
  } catch (err) {
    console.error("Mic Error:", err);
    recordStatus.innerText = "Microphone access denied.";
  }
};

stopBtn.onclick = () => {
  if (!recordingActive || !mediaRecorder) {
    return;
  }

  stopBtn.disabled = true;
  recordStatus.innerText = "Stopping recording...";
  mediaRecorder.stop();
};



function startWaveform(stream) {
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const analyser = audioCtx.createAnalyser();
  const source = audioCtx.createMediaStreamSource(stream);

  source.connect(analyser);
  analyser.fftSize = 256;

  const bufferLength = analyser.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);

  const canvas = document.getElementById("waveform");
  const ctx = canvas.getContext("2d");

  function draw() {
    requestAnimationFrame(draw);

    analyser.getByteFrequencyData(dataArray);

    ctx.fillStyle = "#111";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    let x = 0;
    for (let i = 0; i < bufferLength; i++) {
      let barHeight = dataArray[i];
      ctx.fillStyle = "lime";
      ctx.fillRect(x, canvas.height - barHeight / 2, 3, barHeight / 2);
      x += 4;
    }
  }

  draw();
}



function updateUIEmotion(emotion) {
  const body = document.body;

  if (emotion === "Happy") body.style.background = "#d4f8d4";
  else if (emotion === "Sad") body.style.background = "#d6e4ff";
  else if (emotion === "Angry") body.style.background = "#ffd6d6";
  else body.style.background = "#f5f7fa";
}


const textInput = document.getElementById("textInput");
const textResult = document.getElementById("textResult");

let timer;

textInput.addEventListener("input", () => {
  clearTimeout(timer);

  timer = setTimeout(() => {
    const text = textInput.value.trim();

    if (!text) {
      textResult.innerText = "";
      return;
    }

    fetch("/predict-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    })
    .then(r => r.json())
    .then(d => {
      if (!d.error) {
        textResult.innerText = `Emotion: ${d.emotion} (${d.confidence}%)`;

        updateUIEmotion(d.emotion);
        updateChart(d.emotion);
      } else {
        textResult.innerText = "Error detecting text emotion";
      }
    })
    .catch(() => {
      textResult.innerText = "Server error";
    });

  }, 600);
});



let emotionData = {
  Happy: 0,
  Sad: 0,
  Angry: 0,
  Neutral: 0
};

const chart = new Chart(
  document.getElementById("emotionChart"),
  {
    type: "bar",
    data: {
      labels: ["Happy", "Sad", "Angry", "Neutral"],
      datasets: [{
        label: "Emotion Count",
        data: [0, 0, 0, 0]
      }]
    }
  }
);

function updateChart(emotion) {
  if (emotionData[emotion] !== undefined) {
    emotionData[emotion]++;
  }

  chart.data.datasets[0].data = [
    emotionData.Happy,
    emotionData.Sad,
    emotionData.Angry,
    emotionData.Neutral
  ];

  chart.update();
}

const finalBtn = document.getElementById("checkFinalBtn");
const finalEmotionEl = document.getElementById("finalEmotion");
const finalDetailsEl = document.getElementById("finalDetails");

finalBtn.onclick = async () => {
  try {
    const res = await fetch("/final-emotion");
    const data = await res.json();

    if (data.error) {
      finalEmotionEl.innerText = "No data yet!";
      finalDetailsEl.innerText = "";
      return;
    }

    finalEmotionEl.innerText =
      `Final Emotion: ${data.final_emotion} (${data.confidence}%)`;

    finalDetailsEl.innerText =
      `Text: ${data.details.text?.emotion || "N/A"} | ` +
      `Voice: ${data.details.voice?.emotion || "N/A"}`;

  } catch (err) {
    console.error(err);
    finalEmotionEl.innerText = "Error fetching result";
  }
};


const audioUpload = document.getElementById("audioUpload");
const uploadText = document.getElementById("uploadText");
const uploadResult = document.getElementById("uploadResult");

let debounceTimer;

function autoAnalyze() {
  clearTimeout(debounceTimer);

  debounceTimer = setTimeout(async () => {
    const audioFile = recordedAudioFile || audioUpload.files[0];
    const text = uploadText.value.trim();

    if (!audioFile && !text) {
      uploadResult.innerText = "";
      return;
    }

    const formData = new FormData();
    if (audioFile) formData.append("audio", audioFile);
    if (text) formData.append("text", text);

    try {
      uploadResult.innerText = "🔍 AI is analyzing emotions...";

      const res = await fetch("/predict-all", {
        method: "POST",
        body: formData
      });

      const data = await res.json();

      if (data.error) {
        uploadResult.innerText = "❌ Error: " + data.error;
        return;
      }

      uploadResult.innerText =
        `🎯 Final Emotion: ${data.final_emotion} (${data.confidence}%)\n\n` +
        `💬 Text: ${data.text || "N/A"}\n` +
        `🎤 Voice: ${data.voice || "N/A"}`;

    } catch (err) {
      console.error("Upload Error:", err);
      uploadResult.innerText = "❌ Server Error";
    }

  }, 800);
}

const textFileUpload = document.getElementById("textFileUpload");

textFileUpload.addEventListener("change", () => {
  const file = textFileUpload.files[0];

  if (!file) return;

  const reader = new FileReader();

  reader.onload = function (e) {
    uploadText.value = e.target.result;
    autoAnalyze();
  };

  reader.readAsText(file);
});

audioUpload.addEventListener("change", () => {
  const file = audioUpload.files[0];

  if (file) {
    audioName.innerText = file.name;
    recordedAudioFile = null;
  } else {
    audioName.innerText = "No audio selected";
  }

  autoAnalyze();
});

uploadText.addEventListener("input", autoAnalyze);
