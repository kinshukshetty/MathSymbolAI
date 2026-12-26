/* prediction.js — sends images from any input method to /api/predict and
   renders the result card, top-3 alternatives, errors and uncertainty hints. */

(function () {
  'use strict';

  const resultArea = document.getElementById('resultArea');
  const resultCard = document.getElementById('resultCard');
  const errorCard = document.getElementById('errorCard');
  const errorMessage = document.getElementById('errorMessage');
  const alternativesList = document.getElementById('alternativesList');
  const uncertainBanner = document.getElementById('uncertainBanner');

  // Display-only fallback: some mapping symbol glyphs may be missing in stored data.
  // This does NOT affect prediction, class indices, or backend logic.
  const LATEX_TO_SYMBOL = {
    'pm': '±', 'times': '×', 'div': '÷', 'neq': '≠', 'leq': '≤', 'geq': '≥',
    'approx': '≈', 'sqrt': '√', 'sqrt{}': '√', 'sum': '∑', 'prod': '∏', 'int': '∫',
    'infty': '∞', 'partial': '∂', 'nabla': '∇', 'cdot': '·', 'pi': 'π',
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'theta': 'θ',
    'lambda': 'λ', 'mu': 'μ', 'sigma': 'σ', 'varphi': 'ϕ', 'phi': 'φ',
    'forall': '∀', 'exists': '∃', 'in': '∈', 'subset': '⊂', 'cup': '∪', 'cap': '∩',
    'rightarrow': '→', 'Rightarrow': '⇒', 'equiv': '≡', 'sim': '∼',
    '+': '+', '-': '-', '<': '<', '>': '>', '/': '/'
  };

  function displaySymbol(item) {
    const raw = (item && item.symbol != null) ? String(item.symbol) : '';
    if (raw && raw !== '?') return raw;
    const latex = (item && item.latex != null) ? String(item.latex).trim().replace(/^\\/, '') : '';
    if (latex && LATEX_TO_SYMBOL[latex]) return LATEX_TO_SYMBOL[latex];
    if (latex && latex.length === 1) return latex;
    return raw || '?';
  }

  const predictButtons = {
    canvas: document.getElementById('predictCanvas'),
    webcam: document.getElementById('predictWebcam'),
    upload: document.getElementById('predictUpload')
  };

  // Diagnostic capture state (debug only; no effect on prediction logic).
  let lastPrediction = null;
  let lastBlob = null;
  let lastSource = null;
  const debugIntendedLabel = document.getElementById('debugIntendedLabel');
  const saveDebugCaptureBtn = document.getElementById('saveDebugCaptureBtn');
  const debugCaptureStatus = document.getElementById('debugCaptureStatus');
  const debugComparisonWrap = document.getElementById('debugComparisonWrap');
  const debugComparisonImage = document.getElementById('debugComparisonImage');
  const debugCapturePath = document.getElementById('debugCapturePath');

  function setDebugStatus(text, kind) {
    if (!debugCaptureStatus) return;
    debugCaptureStatus.textContent = text || '';
    debugCaptureStatus.className = 'inline-message' + (kind ? ' ' + kind : '');
  }

  function setLoading(isLoading, source) {
    Object.entries(predictButtons).forEach(([key, button]) => {
      if (key === source && isLoading) {
        button.textContent = 'Recognising…';
        button.disabled = true;
      } else if (!isLoading) {
        const module = { canvas: window.MathSymbolCanvas, webcam: window.MathSymbolWebcam, upload: window.MathSymbolUpload }[key];
        button.textContent = 'Recognise Symbol';
        button.disabled = !(module && module.hasContent && module.hasContent());
      }
    });
  }

  function showError(text) {
    resultCard.hidden = true;
    errorCard.hidden = false;
    resultArea.hidden = false;
    errorMessage.textContent = text;
  }

  function renderAlternative(alternative, rank) {
    const row = document.createElement('div');
    row.className = 'alt-row';

    const rankEl = document.createElement('span');
    rankEl.className = 'alt-rank';
    rankEl.textContent = rank + '.';

    const symbolEl = document.createElement('span');
    symbolEl.className = 'alt-symbol';
    symbolEl.textContent = displaySymbol(alternative);

    const nameEl = document.createElement('span');
    nameEl.className = 'alt-name';
    nameEl.textContent = alternative.name || '';
    nameEl.title = alternative.name || '';

    const bar = document.createElement('div');
    bar.className = 'alt-bar';
    const fill = document.createElement('span');
    fill.style.width = Math.max(0, Math.min(100, Number(alternative.confidence) || 0)) + '%';
    bar.appendChild(fill);

    const pct = document.createElement('span');
    pct.className = 'alt-pct';
    pct.textContent = (Number(alternative.confidence) || 0).toFixed(1) + '%';

    row.append(rankEl, symbolEl, nameEl, bar, pct);
    return row;
  }

  function showResult(data) {
    const top = data.prediction;
    const original = data.original_prediction || data.prediction;
    const correctionApplied = !!(data.correction && data.correction.applied);
    const displayConfidence = Number(original && original.confidence != null ? original.confidence : top.confidence) || 0;

    errorCard.hidden = true;
    resultCard.hidden = false;
    resultArea.hidden = false;

    document.getElementById('resultSymbol').textContent = displaySymbol(top);
    document.getElementById('resultName').textContent = top.name || '—';
    const latex = top.latex ? String(top.latex).trim().replace(/^\\/, '') : '';
    document.getElementById('resultLatex').textContent =
      latex ? (/^[a-zA-Z]+/.test(latex) ? '\\' + latex : latex) : '—';

    // UI clarity: when corrected, show original CNN score for the ORIGINAL prediction
    // (never fabricate/redistribute a calibrated confidence for the correction).
    document.getElementById('resultConfidence').textContent = displayConfidence.toFixed(1) + '%';
    const bar = document.getElementById('resultConfidenceBar');
    bar.style.width = '0%';
    requestAnimationFrame(() => {
      requestAnimationFrame(() => { bar.style.width = Math.max(0, Math.min(100, displayConfidence)) + '%'; });
    });

    const correctionBadge = document.getElementById('correctionBadge');
    const correctionNote = document.getElementById('correctionNote');
    const resultGlyphCaption = document.getElementById('resultGlyphCaption');
    const resultNameLabel = document.getElementById('resultNameLabel');
    const resultConfidenceLabel = document.getElementById('resultConfidenceLabel');
    const confidenceNote = document.getElementById('confidenceNote');
    const alternativesTitle = document.getElementById('alternativesTitle');

    if (correctionApplied) {
      correctionBadge.hidden = false;
      resultGlyphCaption.textContent = 'Final prediction (after correction)';
      resultNameLabel.textContent = 'Final symbol';
      resultConfidenceLabel.textContent = 'Original CNN confidence (original prediction)';
      confidenceNote.textContent = 'Shown score is the CNN\'s original confidence for the original prediction. Probabilities are not redistributed by the correction.';
      alternativesTitle.textContent = 'Original model predictions (top 3, unchanged)';

      const origName = (original && original.name) ? original.name : '—';
      const origSym = displaySymbol(original || {});
      const origConf = (Number(original && original.confidence) || 0).toFixed(1);
      const finalName = top.name || '—';
      const finalSym = displaySymbol(top || {});
      correctionNote.hidden = false;
      correctionNote.textContent =
        `Correction applied: original CNN prediction was ${origSym} (${origName}, ${origConf}%). ` +
        `Final prediction shown as ${finalSym} (${finalName}) based on shape evidence. ` +
        `Original top-3 probabilities are preserved below.`;
    } else {
      correctionBadge.hidden = true;
      correctionNote.hidden = true;
      correctionNote.textContent = '';
      resultGlyphCaption.textContent = 'Predicted symbol';
      resultNameLabel.textContent = 'Symbol';
      resultConfidenceLabel.textContent = 'Model confidence';
      confidenceNote.textContent = 'Model confidence, not a guaranteed probability of correctness.';
      alternativesTitle.textContent = 'Top 3 predictions';
    }

    if (data.uncertain && data.warning) {
      uncertainBanner.textContent = '⚠ ' + data.warning;
      uncertainBanner.hidden = false;
    } else {
      uncertainBanner.hidden = true;
    }

    alternativesList.replaceChildren();
    const originalAlts = (correctionApplied && Array.isArray(data.original_alternatives) && data.original_alternatives.length)
      ? data.original_alternatives
      : (data.alternatives || []);
    originalAlts.forEach((alternative, index) => {
      alternativesList.appendChild(renderAlternative(alternative, index + 1));
    });
    resultArea.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  async function sendImage(blob, source) {
    if (!blob) {
      showError('No image was provided. Please draw, capture or upload a symbol first.');
      return;
    }
    resultArea.hidden = true;
    setLoading(true, source);
    try {
      const formData = new FormData();
      formData.append('image', blob, 'symbol.png');
      const response = await fetch('/api/predict', { method: 'POST', body: formData });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) {
        lastPrediction = null;
        lastBlob = blob;
        lastSource = source;
        showError(data.error || `Prediction failed (HTTP ${response.status}).`);
        return;
      }
      lastPrediction = data;
      lastBlob = blob;
      lastSource = source;
      setDebugStatus('Ready to save this exact input + preprocessed image + top-3.', '');
      if (debugComparisonWrap) debugComparisonWrap.hidden = true;
      showResult(data);
    } catch (error) {
      showError('Could not reach the Flask backend. Make sure the server is running.');
    } finally {
      setLoading(false, source);
    }
  }

  function tryAgain() {
    const active = window.MathSymbolApp.activeTab;
    const module = { canvas: window.MathSymbolCanvas, webcam: window.MathSymbolWebcam, upload: window.MathSymbolUpload }[active];
    if (module && module.reset) module.reset();
    resultArea.hidden = true;
    resultCard.hidden = true;
    errorCard.hidden = true;
  }

  document.getElementById('predictCanvas').addEventListener('click', () => {
    window.MathSymbolCanvas.getBlob().then((blob) => sendImage(blob, 'canvas'));
  });
  document.getElementById('predictWebcam').addEventListener('click', () => {
    window.MathSymbolWebcam.getBlob().then((blob) => sendImage(blob, 'webcam'));
  });
  document.getElementById('predictUpload').addEventListener('click', () => {
    window.MathSymbolUpload.getBlob().then((blob) => sendImage(blob, 'upload'));
  });
  async function saveDebugCapture() {
    if (!lastBlob) {
      setDebugStatus('No capture available yet. Run a prediction first.', 'error');
      return;
    }
    if (!saveDebugCaptureBtn) return;
    saveDebugCaptureBtn.disabled = true;
    saveDebugCaptureBtn.textContent = 'Saving…';
    setDebugStatus('Saving debug capture…', '');
    try {
      const formData = new FormData();
      formData.append('image', lastBlob, 'symbol.png');
      formData.append('source', lastSource || 'unknown');
      formData.append('intended_label', (debugIntendedLabel && debugIntendedLabel.value || '').trim());
      if (lastPrediction) {
        formData.append('prediction_json', JSON.stringify({
          prediction: lastPrediction.prediction,
          alternatives: lastPrediction.alternatives,
          uncertain: lastPrediction.uncertain,
          warning: lastPrediction.warning
        }));
      }
      const response = await fetch('/api/debug/capture', { method: 'POST', body: formData });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) {
        setDebugStatus(data.error || `Debug capture failed (HTTP ${response.status}).`, 'error');
        return;
      }
      setDebugStatus('Debug capture saved.', 'success');
      if (debugComparisonImage && data.comparison_png_base64) {
        debugComparisonImage.src = 'data:image/png;base64,' + data.comparison_png_base64;
      }
      if (debugCapturePath && data.capture_dir) {
        debugCapturePath.textContent = 'Saved to: ' + data.capture_dir;
      }
      if (debugComparisonWrap) debugComparisonWrap.hidden = false;
    } catch (e) {
      setDebugStatus('Could not reach backend to save debug capture.', 'error');
    } finally {
      saveDebugCaptureBtn.disabled = false;
      saveDebugCaptureBtn.textContent = 'Save debug capture';
    }
  }

  document.getElementById('tryAgainButton').addEventListener('click', tryAgain);
  document.getElementById('errorTryAgain').addEventListener('click', tryAgain);
  if (saveDebugCaptureBtn) saveDebugCaptureBtn.addEventListener('click', saveDebugCapture);
})();
