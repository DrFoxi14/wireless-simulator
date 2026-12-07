(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const controlIds = [
    "users", "receivers", "spread", "bandwidth", "frequency", "txPower",
    "nearFar", "noiseFigure", "pathLoss", "shadowing", "taps", "maxDelay",
    "fading", "channelError", "seed"
  ];
  let latestRun = null;

  function mulberry32(seed) {
    let state = seed >>> 0;
    return function random() {
      state += 0x6D2B79F5;
      let value = state;
      value = Math.imul(value ^ (value >>> 15), value | 1);
      value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
      return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussian(random) {
    const u = Math.max(random(), 1e-12);
    const v = random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  }

  function percentile(values, fraction) {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.min(sorted.length - 1, Math.floor(fraction * (sorted.length - 1)))];
  }

  function makeLayout(config, random) {
    const marginX = Math.min(1, config.width * 0.05);
    const marginY = Math.min(1, config.depth * 0.05);
    const users = Array.from({ length: config.users }, () => ({
      x: marginX + random() * (config.width - 2 * marginX),
      y: marginY + random() * (config.depth - 2 * marginY)
    }));

    let receivers;
    if (config.receivers === 1) {
      receivers = [{ x: config.width / 2, y: config.depth / 2 }];
    } else {
      const cols = Math.ceil(Math.sqrt(config.receivers * config.width / config.depth));
      const rows = Math.ceil(config.receivers / cols);
      const xs = Array.from({ length: cols }, (_, i) =>
        config.width * (0.18 + (cols === 1 ? 0.32 : 0.64 * i / (cols - 1)))
      );
      const ys = Array.from({ length: rows }, (_, i) =>
        config.depth * (0.18 + (rows === 1 ? 0.32 : 0.64 * i / (rows - 1)))
      );
      receivers = [];
      for (const y of ys) for (const x of xs) receivers.push({ x, y });
      receivers = receivers.slice(0, config.receivers);
    }
    return { users, receivers };
  }

  function cholesky(matrix) {
    const n = matrix.length;
    const lower = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = matrix[i][j];
        for (let k = 0; k < j; k++) sum -= lower[i][k] * lower[j][k];
        if (i === j) {
          if (!(sum > 0) || !Number.isFinite(sum)) {
            throw new Error("MMSE matrix is not positive definite. Increase spreading factor or receiver count.");
          }
          lower[i][j] = Math.sqrt(sum);
        } else {
          lower[i][j] = sum / lower[j][j];
        }
      }
    }
    return lower;
  }

  function solveCholesky(lower, rhs) {
    const n = lower.length;
    const forward = new Float64Array(n);
    const solution = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let sum = rhs[i];
      for (let j = 0; j < i; j++) sum -= lower[i][j] * forward[j];
      forward[i] = sum / lower[i][i];
    }
    for (let i = n - 1; i >= 0; i--) {
      let sum = forward[i];
      for (let j = i + 1; j < n; j++) sum -= lower[j][i] * solution[j];
      solution[i] = sum / lower[i][i];
    }
    return solution;
  }

  function multiply(a, b) {
    const rows = a.length;
    const inner = b.length;
    const cols = b[0].length;
    const output = Array.from({ length: rows }, () => new Float64Array(cols));
    for (let i = 0; i < rows; i++) {
      for (let k = 0; k < inner; k++) {
        const value = a[i][k];
        if (value === 0) continue;
        for (let j = 0; j < cols; j++) output[i][j] += value * b[k][j];
      }
    }
    return output;
  }

  function simulate(config) {
    const random = mulberry32(config.seed);
    const layout = makeLayout(config, random);
    const userCount = config.users;
    const spreadingFactor = config.spread;
    const receiverCount = config.receivers;
    const observationCount = spreadingFactor * receiverCount;
    const symbolCount = 220;
    const codes = Array.from({ length: userCount }, () =>
      Float64Array.from({ length: spreadingFactor }, () => (random() < 0.5 ? -1 : 1) / Math.sqrt(spreadingFactor))
    );
    const txOffsets = Array.from({ length: userCount }, () => -random() * config.nearFar);
    const txPowers = txOffsets.map((offset) => config.txPower + offset);
    const receivedPower = Array.from({ length: receiverCount }, () => new Float64Array(userCount));
    const distances = Array.from({ length: receiverCount }, () => new Float64Array(userCount));
    const trueH = Array.from({ length: observationCount }, () => new Float64Array(userCount));
    const estimatedH = Array.from({ length: observationCount }, () => new Float64Array(userCount));
    const wavelength = 299792458 / (config.frequency * 1e9);
    const fsplAtOneMeter = 20 * Math.log10(4 * Math.PI / wavelength);

    const ricianK = 10 ** (6 / 10);
    const relativePathPowers = Array.from({ length: config.taps }, (_, i) => Math.exp(-1.15 * i));
    const totalPathPower = relativePathPowers.reduce((a, b) => a + b, 0);
    for (let i = 0; i < relativePathPowers.length; i++) relativePathPowers[i] /= totalPathPower;
    const userChipOffsets = Array.from({ length: userCount }, () =>
      config.maxDelay === 0 ? 0 : Math.floor(random() * spreadingFactor)
    );

    for (let ap = 0; ap < receiverCount; ap++) {
      const apPosition = layout.receivers[ap];
      const rowStart = ap * spreadingFactor;
      for (let user = 0; user < userCount; user++) {
        const userPosition = layout.users[user];
        const distance = Math.max(1, Math.hypot(
          apPosition.x - userPosition.x,
          apPosition.y - userPosition.y
        ));
        const pathLoss = fsplAtOneMeter + 10 * config.pathLossExponent * Math.log10(distance);
        const shadow = gaussian(random) * config.shadowing;
        const powerDbm = txPowers[user] - pathLoss - shadow;
        const powerMw = 10 ** (powerDbm / 10);
        receivedPower[ap][user] = powerDbm;
        distances[ap][user] = distance;

        const effective = new Float64Array(spreadingFactor);
        for (let tap = 0; tap < config.taps; tap++) {
          const diffuseScale = Math.sqrt(relativePathPowers[tap] / 2);
          let tapGain = gaussian(random) * diffuseScale;
          if (config.fading === "rician") {
            tapGain /= Math.sqrt(ricianK + 1);
            if (tap === 0) tapGain += Math.sqrt(ricianK / (ricianK + 1));
          }
          const delay = config.maxDelay === 0
            ? 0
            : Math.floor(random() * (config.maxDelay + 1));
          const shift = (userChipOffsets[user] + delay) % spreadingFactor;
          for (let chip = 0; chip < spreadingFactor; chip++) {
            effective[chip] += tapGain * codes[user][(chip - shift + spreadingFactor) % spreadingFactor];
          }
        }
        const amplitude = Math.sqrt(powerMw);
        for (let chip = 0; chip < spreadingFactor; chip++) {
          const row = rowStart + chip;
          const channelValue = amplitude * effective[chip];
          trueH[row][user] = channelValue;
          const estimationStd = config.channelError * amplitude / Math.sqrt(spreadingFactor);
          estimatedH[row][user] = channelValue + gaussian(random) * estimationStd;
        }
      }
    }

    const noiseDbm = -174 + 10 * Math.log10(config.bandwidth * 1e6) + config.noiseFigure;
    const totalNoiseMw = 10 ** (noiseDbm / 10);
    const noiseVariance = totalNoiseMw / 2;
    const gram = Array.from({ length: userCount }, () => new Float64Array(userCount));
    const cross = Array.from({ length: userCount }, () => new Float64Array(userCount));
    for (let row = 0; row < observationCount; row++) {
      const estimateRow = estimatedH[row];
      const trueRow = trueH[row];
      for (let i = 0; i < userCount; i++) {
        const estimateValue = estimateRow[i];
        for (let j = 0; j <= i; j++) gram[i][j] += estimateValue * estimateRow[j];
        for (let j = 0; j < userCount; j++) cross[i][j] += estimateValue * trueRow[j];
      }
    }
    for (let i = 0; i < userCount; i++) {
      for (let j = 0; j < i; j++) gram[j][i] = gram[i][j];
      gram[i][i] += noiseVariance;
    }

    const lower = cholesky(gram);
    const inverse = Array.from({ length: userCount }, () => new Float64Array(userCount));
    for (let column = 0; column < userCount; column++) {
      const basis = new Float64Array(userCount);
      basis[column] = 1;
      const inverseColumn = solveCholesky(lower, basis);
      for (let row = 0; row < userCount; row++) inverse[row][column] = inverseColumn[row];
    }

    const effectiveChannel = multiply(inverse, cross);
    const invTimesGram = multiply(inverse, gram);
    const sinr = new Float64Array(userCount);
    for (let user = 0; user < userCount; user++) {
      const desired = effectiveChannel[user][user] ** 2;
      let interference = 0;
      let filteredNoiseGain = 0;
      for (let other = 0; other < userCount; other++) {
        if (other !== user) interference += effectiveChannel[user][other] ** 2;
        filteredNoiseGain += invTimesGram[user][other] * inverse[other][user];
      }
      const outputNoise = noiseVariance * Math.max(filteredNoiseGain, 0);
      sinr[user] = 10 * Math.log10(Math.max(
        desired / Math.max(interference + outputNoise, 1e-30),
        1e-30
      ));
    }

    const errors = new Uint32Array(userCount);
    const symbols = new Float64Array(userCount);
    const matched = new Float64Array(userCount);
    const samples = new Float64Array(observationCount);
    for (let symbol = 0; symbol < symbolCount; symbol++) {
      for (let user = 0; user < userCount; user++) {
        symbols[user] = random() < 0.5 ? 1 : -1;
      }
      for (let row = 0; row < observationCount; row++) {
        let sample = 0;
        const channelRow = trueH[row];
        for (let user = 0; user < userCount; user++) sample += channelRow[user] * symbols[user];
        samples[row] = sample + gaussian(random) * Math.sqrt(noiseVariance);
      }
      matched.fill(0);
      for (let row = 0; row < observationCount; row++) {
        const sample = samples[row];
        const channelRow = estimatedH[row];
        for (let user = 0; user < userCount; user++) matched[user] += channelRow[user] * sample;
      }
      const estimates = solveCholesky(lower, matched);
      for (let user = 0; user < userCount; user++) {
        const detected = estimates[user] < 0 ? -1 : 1;
        if (detected !== symbols[user]) errors[user]++;
      }
    }

    const perUserBer = Array.from(errors, (count) => count / symbolCount);
    const averagePower = Array.from({ length: userCount }, (_, user) => {
      const meanMw = receivedPower.reduce((sum, apPower) => sum + 10 ** (apPower[user] / 10), 0) / receiverCount;
      return 10 * Math.log10(Math.max(meanMw, 1e-30));
    });
    const aggregateBer = errors.reduce((sum, count) => sum + count, 0) / (userCount * symbolCount);
    const bandwidthHz = config.bandwidth * 1e6;
    const grossRate = bandwidthHz / spreadingFactor;
    const netRate = grossRate * 0.82 * 0.8;
    const perApLoad = userCount / spreadingFactor;
    const jointLoad = userCount / (receiverCount * spreadingFactor);
    const berBuckets = [0, 0, 0, 0, 0];
    for (const value of perUserBer) {
      if (value === 0) berBuckets[0]++;
      else if (value < 0.01) berBuckets[1]++;
      else if (value < 0.05) berBuckets[2]++;
      else if (value < 0.15) berBuckets[3]++;
      else berBuckets[4]++;
    }

    const users = layout.users.map((position, index) => ({
      id: index + 1,
      x: position.x,
      y: position.y,
      txPowerDbm: txPowers[index],
      receivedPowerDbm: averagePower[index],
      minDistanceM: Math.min(...distances.map((row) => row[index])),
      ber: perUserBer[index],
      sinrDb: sinr[index]
    }));

    return {
      config, layout, users, aggregateBer,
      medianBer: median(perUserBer),
      p95Ber: percentile(perUserBer, 0.95),
      medianSinr: median(Array.from(sinr)),
      p05Sinr: percentile(Array.from(sinr), 0.05),
      medianPower: median(averagePower),
      weakestPower: Math.min(...averagePower),
      noiseDbm, netRate, grossRate,
      targetFits: netRate >= config.targetKbps * 1000,
      pcm16Fits: netRate >= 768000,
      pcm24Fits: netRate >= 1152000,
      jointLoad, perApLoad, berBuckets, symbolCount
    };
  }

  function drawMap(result) {
    const canvas = $("venueMap");
    const context = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;
    const pad = 34;
    const cfg = result.config;
    const scaleX = (width - pad * 2) / cfg.width;
    const scaleY = (height - pad * 2) / cfg.depth;
    const x = (value) => pad + value * scaleX;
    const y = (value) => height - pad - value * scaleY;

    context.clearRect(0, 0, width, height);
    context.fillStyle = "#0a1520";
    context.fillRect(0, 0, width, height);
    context.strokeStyle = "rgba(151, 185, 204, .10)";
    context.lineWidth = 1;
    for (let gx = 0; gx <= cfg.width; gx += 5) {
      context.beginPath(); context.moveTo(x(gx), pad); context.lineTo(x(gx), height - pad); context.stroke();
    }
    for (let gy = 0; gy <= cfg.depth; gy += 5) {
      context.beginPath(); context.moveTo(pad, y(gy)); context.lineTo(width - pad, y(gy)); context.stroke();
    }
    context.strokeStyle = "rgba(161, 197, 216, .65)";
    context.lineWidth = 1.5;
    context.strokeRect(pad, pad, width - 2 * pad, height - 2 * pad);

    const links = [...result.users].sort((a, b) => a.sinrDb - b.sinrDb).slice(0, 8);
    for (let i = 0; i < links.length; i++) {
      const receiver = result.layout.receivers[i % result.layout.receivers.length];
      context.beginPath();
      context.moveTo(x(receiver.x), y(receiver.y));
      context.lineTo(x(links[i].x), y(links[i].y));
      context.strokeStyle = "rgba(77, 212, 208, .16)";
      context.lineWidth = 1;
      context.stroke();
    }

    result.users.forEach((user) => {
      const color = user.ber > 0.15 ? "#ff7777" : user.ber > 0.05 ? "#f5b75b" : "#6ce0b1";
      context.beginPath();
      context.arc(x(user.x), y(user.y), 3.2, 0, Math.PI * 2);
      context.fillStyle = color;
      context.fill();
    });

    result.layout.receivers.forEach((receiver, index) => {
      const px = x(receiver.x);
      const py = y(receiver.y);
      context.fillStyle = "rgba(67, 205, 220, .16)";
      context.beginPath(); context.arc(px, py, 13, 0, Math.PI * 2); context.fill();
      context.strokeStyle = "#59d5e0";
      context.lineWidth = 2;
      context.strokeRect(px - 6, py - 6, 12, 12);
      context.fillStyle = "#c8f4f4";
      context.font = "600 10px ui-monospace, monospace";
      context.fillText("RX" + String(index + 1).padStart(2, "0"), px + 10, py - 10);
    });
  }

  function renderDistribution(buckets, total) {
    const labels = [
      ["0 errors", "zero"],
      ["0–1%", "low"],
      ["1–5%", "mild"],
      ["5–15%", "high"],
      [">15%", "critical"]
    ];
    $("berDistribution").innerHTML = labels.map(([label, key], index) => {
      const count = buckets[index];
      const percent = total ? (100 * count / total) : 0;
      return "<div class='distribution-row'><span>" + label +
        "</span><div class='distribution-track'><i class='distribution-fill " + key +
        "' style='width:" + percent.toFixed(2) + "%'></i></div><b>" + count + "</b></div>";
    }).join("");
  }

  function renderWeakUsers(users) {
    const worst = [...users].sort((a, b) => a.sinrDb - b.sinrDb).slice(0, 6);
    $("weakUsers").innerHTML = worst.map((user) => {
      const state = user.ber > 0.15 ? "critical" : user.ber > 0.05 ? "warning" : "stable";
      return "<div class='weak-user'><span class='user-id'>MIC " +
        String(user.id).padStart(2, "0") + "</span><span class='user-power'>" +
        user.receivedPowerDbm.toFixed(1) + " dBm</span><span class='user-sinr'>" +
        user.sinrDb.toFixed(1) + " dB</span><span class='state-dot " + state + "'></span></div>";
    }).join("");
  }

  function renderRate(result) {
    const target = result.config.targetKbps * 1000;
    const percent = Math.min(100, result.netRate / target * 100);
    $("rateBudget").innerHTML =
      "<div class='rate-main'><strong>" + (result.netRate / 1000).toFixed(1) +
      "</strong><span>kbit/s per user (estimated)</span></div>" +
      "<div class='rate-track'><i style='width:" + percent.toFixed(1) + "%'></i></div>" +
      "<div class='rate-line'><span>Configured target</span><b>" +
      result.config.targetKbps.toFixed(0) + " kbit/s</b></div>" +
      "<div class='rate-line'><span>Raw PCM 48 kHz / 16-bit mono</span><b class='" +
      (result.pcm16Fits ? "fit" : "no-fit") + "'>" +
      (result.pcm16Fits ? "Fits" : "Does not fit") + "</b></div>" +
      "<div class='rate-line'><span>Raw PCM 48 kHz / 24-bit mono</span><b class='" +
      (result.pcm24Fits ? "fit" : "no-fit") + "'>" +
      (result.pcm24Fits ? "Fits" : "Does not fit") + "</b></div>" +
      "<p class='micro-note'>Rate estimate assumes BPSK, 82% protocol efficiency and 0.80 FEC rate. No actual FEC or codec is applied.</p>";
  }

  function renderResult(result) {
    $("aggregateBer").textContent = (result.aggregateBer * 100).toFixed(3) + "%";
    $("medianSinr").textContent = result.medianSinr.toFixed(1) + " dB";
    $("weakestSinr").textContent = result.p05Sinr.toFixed(1) + " dB";
    $("medianPower").textContent = result.medianPower.toFixed(1) + " dBm";
    $("noiseFloor").textContent = result.noiseDbm.toFixed(1) + " dBm";
    $("runSummary").textContent =
      result.config.users + " users · " + result.config.receivers + " RX sites · SF " +
      result.config.spread + " · " + result.config.bandwidth + " MHz · " +
      result.symbolCount + " symbols/user";
    $("loadSummary").textContent =
      "Joint observation load " + result.jointLoad.toFixed(3) +
      " · per-receiver code load " + result.perApLoad.toFixed(2);
    $("resultStatus").textContent = result.targetFits
      ? "Target bitrate fits nominal budget"
      : "Target bitrate exceeds nominal budget";
    $("resultStatus").className = result.targetFits ? "status-line good" : "status-line warning";
    renderDistribution(result.berBuckets, result.config.users);
    renderWeakUsers(result.users);
    renderRate(result);
    drawMap(result);
    latestRun = result;
    $("exportCsv").disabled = false;
  }

  function readConfig() {
    return {
      users: Number($("users").value),
      receivers: Number($("receivers").value),
      spread: Number($("spread").value),
      bandwidth: Number($("bandwidth").value),
      frequency: Number($("frequency").value),
      txPower: Number($("txPower").value),
      nearFar: Number($("nearFar").value),
      noiseFigure: Number($("noiseFigure").value),
      pathLossExponent: Number($("pathLoss").value),
      shadowing: Number($("shadowing").value),
      taps: Number($("taps").value),
      maxDelay: Number($("maxDelay").value),
      fading: $("fading").value,
      channelError: Number($("channelError").value) / 100,
      seed: Number($("seed").value) || 20261207,
      targetKbps: Number($("targetKbps").value) || 96,
      width: 30,
      depth: 20
    };
  }

  function syncLabels() {
    const values = {
      users: $("users").value,
      receivers: $("receivers").value,
      txPower: $("txPower").value + " dBm",
      nearFar: $("nearFar").value + " dB",
      noiseFigure: $("noiseFigure").value + " dB",
      pathLoss: Number($("pathLoss").value).toFixed(1),
      shadowing: $("shadowing").value + " dB",
      taps: $("taps").value,
      maxDelay: $("maxDelay").value + " chips",
      channelError: $("channelError").value + "%"
    };
    for (const [id, value] of Object.entries(values)) $(id + "Value").textContent = value;
  }

  function run() {
    const button = $("runSimulation");
    button.disabled = true;
    button.innerHTML = "<span class='spinner'></span> Simulating channel…";
    $("resultStatus").textContent = "Generating channel and detecting users";
    $("resultStatus").className = "status-line";
    window.setTimeout(() => {
      try {
        const result = simulate(readConfig());
        renderResult(result);
      } catch (error) {
        $("resultStatus").textContent = error.message || "Simulation failed";
        $("resultStatus").className = "status-line warning";
      } finally {
        button.disabled = false;
        button.textContent = "Run simulation";
      }
    }, 30);
  }

  function exportCsv() {
    if (!latestRun) return;
    const rows = [
      ["user_id", "tx_power_dbm", "mean_received_power_dbm", "min_distance_m", "ber", "post_detection_sinr_db"],
      ...latestRun.users.map((user) => [
        user.id, user.txPowerDbm.toFixed(3), user.receivedPowerDbm.toFixed(3),
        user.minDistanceM.toFixed(3), user.ber.toFixed(6), user.sinrDb.toFixed(3)
      ])
    ];
    const csv = rows.map((row) => row.join(",")).join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "wireless-simulator-users.csv";
    anchor.click();
    URL.revokeObjectURL(url);
  }

  function init() {
    controlIds.forEach((id) => {
      $(id).addEventListener("input", syncLabels);
      $(id).addEventListener("change", syncLabels);
    });
    $("runSimulation").addEventListener("click", run);
    $("exportCsv").addEventListener("click", exportCsv);
    $("targetKbps").addEventListener("input", () => {
      $("targetKbpsValue").textContent = $("targetKbps").value + " kbit/s";
    });
    syncLabels();
    run();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
