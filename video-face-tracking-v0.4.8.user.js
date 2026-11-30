// ==UserScript==
// @name         平板视频 AI 精致全妆 V0.4.8
// @namespace    local.video.face-tracking
// @version      0.4.8
// @description  本地实时亮肤磨皮、下颌轻收和渐变水光唇
// @match        https://*/*
// @match        http://*/*
// @run-at       document-idle
// @grant        none
// ==/UserScript==
(() => {


  const VERSION = '0.4.8';
  const MP_VERSION = '1.2.3';
  const CDN_BASES = [
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3',
    'https://unpkg.com/@mediapipe/tasks-vision@1.2.3'
  ];
  const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task?download=1';
  const INTERVAL = 150;
  const SEARCH_AREAS = {
    full: { fraction: 1, next: 'center', label: '扫描整幅画面' },
    center: { fraction: 0.55, next: 'tight', label: '补扫中央区域' },
    tight: { fraction: 0.40, next: 'left', label: '补扫较远的中央人脸' },
    left: { fraction: 0.40, left: 0.05, next: 'right', label: '补扫画面左侧' },
    right: { fraction: 0.40, left: 0.55, next: 'full', label: '补扫画面右侧' },
    recent: { next: 'full', label: '按上一次的人脸大小补扫' }
  };
  const MISS_LIMIT = 3;
  const RECENT_FACE_MS = 2500;
  const RECENT_RECOVERY_WINDOW_MS = 1400;
  const RECENT_FACE_PADDING = 1.8;
  const RECENT_CROP_MIN_PX = 96;
  const RECENT_RECENTER_FRACTION = 0.28;
  const RECENT_RESIZE_RATIO = 1.35;
  const CROP_RETRY_MS = 2500;
  const HOST_ID = 'vdf048-host';
  const LIP_OUTER = [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185];
  const LIP_INNER = [78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191];
  const FACE_MASK_LOOPS = {
    oval: [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109],
    eyeA: [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],
    eyeB: [263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249],
    browA: [70,63,105,66,107,55,65,52,53,46],
    browB: [300,293,334,296,336,285,295,282,283,276],
    noseA: [98,97,2,94,141,125],
    noseB: [327,326,2,94,370,354],
    lips: LIP_OUTER,
    mouth: LIP_INNER
  };
  const DEFAULTS = { bright:82, smooth:79, slim:25, lipstick:91, blush:33, eye:65, eyes:18, chin:15, mid:38 };
  const LIMITS = { slim:30, eyes:30, chin:30 };
  const RETOUCH = { skinAlpha:.79, lift:.49, cream:.12, smooth:1.24, blushAlpha:.34,
    lipAlpha:.94, lipCap:.85, gloss:.30, cheekColor:[224,147,139], lipColor:[217,58,93] };
  const DETAIL = {
    linerWidthPx:1.8, wingLengthPx:3.2, linerAlpha:.37, linerColor:[51,31,22],
    underEyeOffsetPx:4, underEyeWidthPx:2.4, underEyeAlpha:.22, underEyeShade:.013, underEyeColor:[242,209,168],
    browAlpha:.25, browColor:[82,59,46], eyeWarp:.26,
    highlightAlpha:.21, contourAlpha:.12, highlightColor:[255,236,208], contourColor:[116,91,75],
    chinRadius:.33, chinLift:.30, chinNarrow:.38,
    midFoldWidth:.108, midSmooth:.52, midLift:.048
  };
  const CONTROL_LABELS = { bright:'亮肤', smooth:'磨皮', slim:'瘦脸', lipstick:'唇色', blush:'腮红', eye:'眼妆', eyes:'大眼', chin:'下巴', mid:'面中' };
  const controlsForRetouch = Object.keys(CONTROL_LABELS);
  const makeup = { mode:'original', ...DEFAULTS };
  const tracksMakeup = () => makeup.mode === 'beauty';
  const tracksFace = () => tracksMakeup() || makeup.mode === 'grid';
  const stages = {
    bootstrap: ['启动模块 Worker', 8000],
    module: ['加载 MediaPipe JS', 30000],
    fileset: ['解析 WASM 路径', 5000],
    model: ['下载本地推理模型', 60000],
    wasm: ['载入 WASM 脚本', 30000],
    graph: ['载入 WASM 二进制并创建跟踪器', 60000],
    frame: ['处理视频帧', 6000],
    reset: ['重建视频跟踪图', 20000]
  };

  // This factory uses only its arguments and browser globals. The same code runs in both realms.
  function createRuntime({ bases, modelUrl, delegate, inWorker, signal, stage }) {
    let vision, fileset, modelBytes, task, graphCanvas, selectedBase;
    let lastTimestamp = -1;

    function check() {
      if (signal.aborted) throw signal.reason;
    }

    function close() {
      try { task?.close(); }
      finally {
        task = null;
        if (graphCanvas) {
          const gl = graphCanvas.getContext('webgl2') || graphCanvas.getContext('webgl');
          gl?.getExtension('WEBGL_lose_context')?.loseContext();
        }
        graphCanvas = null;
      }
    }

    async function init() {
      const failures = [];
      let resolver;
      for (const base of bases) {
        stage('module', { base });
        try {
          vision = await import(base + '/vision_bundle.mjs');
          resolver = vision.FilesetResolver;
          check();
          if (typeof vision.FaceLandmarker?.createFromOptions !== 'function' ||
              typeof resolver?.forVisionTasks !== 'function') throw new Error('MediaPipe 导出不完整');
        } catch (error) {
          check();
          failures.push(base + ' · ' + (error.message || String(error)));
          continue;
        }
        selectedBase = base;
        break;
      }
      if (!selectedBase) throw new Error(failures.join('；'));
      modelBytes = await loadModel(modelUrl, true);
      let details;
      const loaderFailures = [];
      const wasmBases = inWorker ? new Set([selectedBase, ...bases]) : [selectedBase];
      for (const wasmBase of wasmBases) {
        stage('fileset', { base: selectedBase, wasmBase });
        fileset = await resolver.forVisionTasks(wasmBase + '/wasm', inWorker);
        check();
        details = { base: selectedBase, wasmBase, wasmLoader: fileset.wasmLoaderPath, wasmBinary: fileset.wasmBinaryPath };
        if (!inWorker) break;
        stage('wasm', { ...details, previousLoaderError: loaderFailures.at(-1) || null });
        try {
          // Each loader and its binary use the same pinned CDN version.
          await import(fileset.wasmLoaderPath);
          check();
          if (typeof self.ModuleFactory !== 'function') throw new Error('WASM 模块未提供 ModuleFactory');
          break;
        } catch (error) {
          check();
          loaderFailures.push(String(error?.message || error).slice(0, 300));
          fileset = null;
        }
      }
      if (!fileset) throw new Error(loaderFailures.join('；'));
      const { FaceLandmarker } = vision;
      stage('graph', details);
      graphCanvas = makeCanvas();
      const instance = await FaceLandmarker.createFromOptions(fileset, {
        canvas: graphCanvas,
        baseOptions: { modelAssetBuffer: modelBytes, delegate },
        runningMode: 'VIDEO',
        numFaces: 1,
        minFaceDetectionConfidence: 0.4,
        minFacePresenceConfidence: 0.45,
        minTrackingConfidence: 0.5,
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: false
      });
      task = instance;
      modelBytes = null;
      if (signal.aborted) {
        close();
        check();
      }
      const pairs = list => (list || []).map(({ start, end }) => [start, end]);
      return {
        tessellation: pairs(FaceLandmarker.FACE_LANDMARKS_TESSELATION),
        oval: pairs(FaceLandmarker.FACE_LANDMARKS_FACE_OVAL),
        lips: pairs(FaceLandmarker.FACE_LANDMARKS_LIPS),
        leftEye: pairs(FaceLandmarker.FACE_LANDMARKS_LEFT_EYE),
        rightEye: pairs(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE),
        leftBrow: pairs(FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW),
        rightBrow: pairs(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW)
      };
    }

    function makeCanvas() {
      return inWorker ? new OffscreenCanvas(1, 1) : document.createElement('canvas');
    }

    async function loadModel(url, packageFile) {
      stage('model', { url });
      const response = await fetch(url, { mode: 'cors', credentials: 'omit', cache: 'force-cache', signal });
      if (!response.ok || response.status === 206) throw new Error('模型响应 HTTP ' + response.status + '，需要完整文件');
      const bytes = new Uint8Array(await response.arrayBuffer());
      check();
      if (!packageFile) {
        if (bytes.length < 1000000 || String.fromCharCode(...bytes.subarray(4, 8)) !== 'TFL3') {
          throw new Error('肤色分割模型格式错误');
        }
      } else {
        const tail = bytes.subarray(Math.max(0, bytes.length - 65557));
        if (bytes.length < 1000000 || !tail.some((byte, index) =>
          byte === 80 && tail[index + 1] === 75 && tail[index + 2] === 5 && tail[index + 3] === 6)) {
          throw new Error('模型文件不完整（缺少任务包 ZIP 目录）');
        }
      }
      return bytes;
    }

    async function reset() {
      check();
      // MediaPipe 1.2.3 refreshes the calculator graph when options are applied.
      // Changing mode explicitly ensures a fresh VIDEO graph and clears temporal tracking.
      await task.setOptions({ runningMode: 'IMAGE' });
      check();
      await task.setOptions({ runningMode: 'VIDEO' });
      check();
    }

    function detect(input, timestamp) {
      check();
      const started = performance.now();
      lastTimestamp = Math.max(lastTimestamp + 1, timestamp);
      const result = task.detectForVideo(input, lastTimestamp);
      return {
        latency: performance.now() - started,
        faces: result.faceLandmarks.map(face => face.map(p => [p.x, p.y, p.z || 0]))
      };
    }

    return { init, reset, detect, close };
  }

  function workerEntry(createRuntime) {
    let runtime;
    let busy = false;
    self.onmessage = async ({ data }) => {
      const { id, type, bitmap, timestamp } = data;
      const send = (kind, detail) => self.postMessage({ id, kind, ...detail });
      try {
        if (busy) throw new Error('Worker 收到重叠的任务');
        busy = true;
        let value;
        if (type === 'init') {
          runtime = createRuntime({
            ...data.options,
            inWorker: true,
            signal: new AbortController().signal,
            stage: (stage, detail) => send('stage', { stage, detail })
          });
          value = await runtime.init();
        } else if (type === 'reset') {
          await runtime.reset();
        } else if (type === 'frame') {
          value = runtime.detect(bitmap, timestamp);
        }
        send('result', { value });
      } catch (error) {
        send('error', { message: error.message || String(error) });
      } finally {
        bitmap?.close();
        busy = false;
      }
    };
  }

  function makeWorkerSource() {
    return '(' + workerEntry.toString() + ')(' + createRuntime.toString() + ');';
  }

  function engineError(stage, message) {
    return Object.assign(new Error(message), { stage });
  }

  function createWorkerEngine(config, onStage, onFailure) {
    const url = URL.createObjectURL(new Blob([makeWorkerSource()], { type: 'text/javascript' }));
    let worker;
    try { worker = new Worker(url, { type: 'module', name: 'vdf048-' + config.delegate }); }
    catch (error) { URL.revokeObjectURL(url); throw error; }
    let nextId = 0, pending = null, timer, disposed = false;
    let phase = 'bootstrap';

    function finish(error, value) {
      if (!pending) return;
      const request = pending;
      pending = null;
      clearTimeout(timer);
      if (error) request.reject(error); else request.resolve(value);
    }

    function stage(name, detail) {
      phase = name;
      clearTimeout(timer);
      timer = setTimeout(() => {
        const error = engineError(name, stages[name][0] + '超时（' + stages[name][1] / 1000 + ' 秒）');
        close(error);
      }, stages[name][1]);
      if (name !== 'frame') onStage(name, detail);
    }

    function close(error = engineError(phase, 'Worker 已停止')) {
      if (disposed) return;
      const wasPending = !!pending;
      disposed = true;
      worker.terminate();
      URL.revokeObjectURL(url);
      finish(error);
      if (!wasPending && !error.stopped) onFailure(error);
    }

    function request(type, fields = {}, transfer = []) {
      return new Promise((resolve, reject) => {
        if (disposed || pending) { reject(engineError(phase, 'Worker 无法接受当前请求')); return; }
        const id = ++nextId;
        pending = { id, resolve, reject };
        stage(type === 'init' ? 'bootstrap' : type);
        try { worker.postMessage({ id, type, ...fields }, transfer); }
        catch (error) { finish(engineError(phase, error.message)); }
      });
    }

    worker.onmessage = ({ data }) => {
      if (pending?.id !== data.id) return;
      if (data.kind === 'stage') stage(data.stage, data.detail);
      if (data.kind === 'result') finish(null, data.value);
      if (data.kind === 'error') finish(engineError(phase, data.message));
    };
    worker.onerror = event => {
      event.preventDefault();
      close(engineError(phase, event.message || '模块 Worker 执行失败，检查 CSP 或 Worker 支持'));
    };
    worker.onmessageerror = () => close(engineError(phase, 'Worker 消息反序列化失败'));
    return {
      init: () => request('init', { options: config }),
      reset: () => request('reset'),
      frame: (bitmap, timestamp) => request('frame', { bitmap, timestamp }, [bitmap]),
      close: () => close(Object.assign(new Error('Worker 已停止'), { stopped: true }))
    };
  }

  let mainPending = null;
  function createMainEngine(config, onStage) {
    const controller = new AbortController();
    let phase = 'module', timer, rejectWait;
    const runtime = createRuntime({
      ...config, inWorker: false, signal: controller.signal, stage
    });

    function stage(name, detail) {
      phase = name;
      onStage(name, detail);
      clearTimeout(timer);
      timer = setTimeout(() => {
        const error = engineError(name, stages[name][0] + '超时，底层调用退出前保持隔离');
        controller.abort(error);
        rejectWait?.(error);
      }, stages[name][1]);
    }

    function run(operation) {
      if (mainPending) return Promise.reject(engineError(phase, '上一次主线程调用仍在退出，请刷新页面后重试'));
      return new Promise((resolve, reject) => {
        rejectWait = reject;
        const pending = Promise.resolve().then(operation);
        mainPending = pending;
        const clear = () => {
          if (mainPending === pending) mainPending = null;
          clearTimeout(timer);
          rejectWait = null;
        };
        pending.then(value => { clear(); resolve(value); }, error => {
          clear();
          reject(error.stage ? error : engineError(phase, error.message || String(error)));
        });
      });
    }

    return {
      init: () => run(runtime.init),
      reset: () => run(() => { stage('reset'); return runtime.reset(); }),
      frame: (canvas, timestamp) => runtime.detect(canvas, timestamp),
      close() {
        const error = engineError(phase, '主线程任务已停止');
        controller.abort(error);
        rejectWait?.(error);
        const pending = mainPending;
        const dispose = () => { try { runtime.close(); } catch (error) { console.warn('Face Landmarker close', error); } };
        if (pending) pending.then(dispose, dispose); else dispose();
      }
    };
  }


  let host, shadow, ui, overlay, overlayCtx;
  let videos = [], selectedVideo = null, pendingStart = null, session = null, report = {};
  let geometryFrame = 0, fullInfo = {}, requestedFullscreen = null;
  const protectedVideos = new WeakSet();
  const isProtected = video => !!(video && (video.mediaKeys || protectedVideos.has(video)));
  const nowISO = () => new Date().toISOString();
  const round = value => Math.round(value * 100) / 100;
  const status = value => { ui.status.textContent = value; };

  function record(list, data, limit = 80) {
    report[list].push({ at: nowISO(), ...data });
    if (report[list].length > limit) report[list].shift();
  }

  function safeError(error) {
    return (error?.message || String(error)).replace(/https?:\/\/[^\s'";)]+/g, url =>
      url.startsWith('https://cdn.jsdelivr.net/') || url.startsWith('https://unpkg.com/') ||
      url.startsWith('https://storage.googleapis.com/mediapipe-models/') ? url : '[URL]')
      .slice(0, 680);
  }

  function videoMeta(video) {
    if (!video) return null;
    const rect = video.getBoundingClientRect();
    const quality = video.getVideoPlaybackQuality?.();
    return {
      resolution: [video.videoWidth, video.videoHeight],
      displayed: [Math.round(rect.width), Math.round(rect.height)],
      paused: video.paused, seeking: video.seeking, ended: video.ended,
      currentTime: round(video.currentTime), playbackRate: video.playbackRate,
      protected: isProtected(video),
      totalVideoFrames: quality?.totalVideoFrames ?? null,
      droppedVideoFrames: quality?.droppedVideoFrames ?? null
    };
  }

  function newReport() {
    return {
      version: VERSION, packageVersion: MP_VERSION, model: 'face_landmarker float16 v1',
      makeup: { ...makeup, visible: false },
      portrait: { stage:'idle', skin:false, slim:false, lips:false, blush:false, eye:false, eyes:false, chin:false, mid:false, renderMs:null },
      engineMode: 'not-started', delegate: null, initializationStage: null,
      fullscreen: null, lastFullscreen: null, selectedVideo: null,
      faceCount: 0, landmarkCounts: [], peakFaceCount: 0, lastDetectedLandmarkCounts: [],
      inferenceFPS: 0, videoRenderFPS: null, videoRenderFPSSource: null, completedInferences: 0,
      detection: { ...Object.fromEntries(Object.keys(SEARCH_AREAS).map(area => [area, { frames: 0, hits: 0 }])), searchResets: 0,
        consecutiveMisses: 0, lastHitVideoTime: null, currentSearch: 'full', lastRecentCropPx: null },
      lastInferenceMs: null, averageInferenceMs: null, p95InferenceMs: null,
      configuredInferenceIntervalMs: INTERVAL, resetsAfterSeekOrResume: 0, discardedResults: 0,
      initializationHistory: [], errors: [], events: [], startedAt: null, stoppedAt: null
    };
  }

  function statistics(s) {
    const now = performance.now();
    if (s) {
      s.inferenceStamps = s.inferenceStamps.filter(time => time >= now - 5000);
      const windowMs = s.rateStart === null ? 0 : Math.min(5000, now - s.rateStart);
      report.inferenceFPS = windowMs >= 1000 ? round(s.inferenceStamps.length * 1000 / windowMs) : 0;
      while (s.renderStamps.length > 1 && s.renderStamps[0][0] < now - 5000) s.renderStamps.shift();
      const first = s.renderStamps[0], last = s.renderStamps.at(-1);
      report.videoRenderFPS = first && last[0] - first[0] >= 500 && now - last[0] < 1200
        ? round((last[1] - first[1]) * 1000 / (last[0] - first[0])) : null;
    }
    const show = value => value == null ? '—' : value.toFixed(1);
    ui.faces.textContent = report.faceCount;
    ui.fps.textContent = show(report.inferenceFPS);
    ui.render.textContent = show(report.videoRenderFPS);
    ui.latency.textContent = report.lastInferenceMs == null ? '—' : show(report.lastInferenceMs) + ' ms';
    ui.delegate.textContent = report.delegate ? report.engineMode + ' / ' + report.delegate : '待初始化';
  }

  function showReport(full = false) {
    statistics(session);
    if (session) summarizeLatencies(session);
    report.selectedVideo = videoMeta(selectedVideo);
    report.fullscreen = fullInfo;
    const snapshot = full ? report : {
      ...report,
      initializationHistory: report.initializationHistory.slice(-2).map(({ stage, mode, delegate, wasmBase, previousLoaderError }) =>
        ({ stage, mode, delegate, wasmBase, previousLoaderError })),
      errors: report.errors.slice(-3).map(error => ({ ...error, message: error.message.slice(0, 300) })),
      events: report.events.filter(event => !['waiting', 'playing'].includes(event.type)).slice(-6)
    };
    ui.output.value = JSON.stringify(snapshot, null, full ? 2 : 0);
  }

  function summarizeLatencies(s) {
    if (!s.latencies.length) return;
    const sorted = s.latencies.slice().sort((a, b) => a - b);
    report.averageInferenceMs = round(sorted.reduce((sum, value) => sum + value, 0) / sorted.length);
    report.p95InferenceMs = round(sorted[Math.ceil(sorted.length * 0.95) - 1]);
  }

  function scanVideos() {
    const found = [];
    function collect(root) {
      found.push(...root.querySelectorAll('video'));
      for (const el of root.querySelectorAll('*')) {
        if (el !== host && el.shadowRoot) collect(el.shadowRoot);
      }
    }
    collect(document);
    function area(video) {
      const rect = video.getBoundingClientRect();
      return rect.width * rect.height;
    }
    videos = found.sort((a, b) => Number(!b.paused) - Number(!a.paused) || area(b) - area(a));
    ui.videoSelect.replaceChildren();
    videos.forEach((video, index) => {
      const label = (index + 1) + '. ' + (video.videoWidth || '?') + '×' + (video.videoHeight || '?') +
        (video.paused ? ' 暂停' : ' 播放') + (isProtected(video) ? '（受保护）' : '');
      ui.videoSelect.add(new Option(label, String(index)));
    });
    if (!videos.includes(selectedVideo)) {
      if (session) stopTracking('视频元素已替换，请选择新视频并重新启动');
      selectedVideo = videos[0] || null;
      observeVideo();
    }
    if (selectedVideo) ui.videoSelect.value = String(videos.indexOf(selectedVideo));
    syncFullscreen();
    if (!session && !report.startedAt) {
      status(videos.length ? '请选择目标视频并启动。' : '未发现网页视频，开始播放后重扫。');
    }
  }

  function searchRegion(s) {
    if (s.activeFaceRegion) return s.activeFaceRegion;
    const { fraction, left } = SEARCH_AREAS[s.search];
    const offset = (1 - fraction) / 2;
    return { widthFraction: fraction, heightFraction: fraction, left: left ?? offset, top: offset };
  }

  function recentFaceRegion(points, now, video) {
    const { videoWidth, videoHeight } = video;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const [x, y] of points) {
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
    const faceExtent = Math.max((maxX - minX) * videoWidth, (maxY - minY) * videoHeight);
    if (!Number.isFinite(faceExtent) || faceExtent <= 0 || !videoWidth || !videoHeight) return null;
    const edge = Math.round(Math.max(RECENT_CROP_MIN_PX, faceExtent * RECENT_FACE_PADDING));
    const width = Math.min(videoWidth, edge);
    const height = Math.min(videoHeight, edge);
    const bound = (center, side, limit) =>
      Math.max(0, Math.min(limit - side, Math.round(center * limit - side / 2)));
    return {
      widthFraction: width / videoWidth,
      heightFraction: height / videoHeight,
      left: bound((minX + maxX) / 2, width, videoWidth) / videoWidth,
      top: bound((minY + maxY) / 2, height, videoHeight) / videoHeight,
      at: now
    };
  }

  function recentCropMoved(current, next) {
    const changedAxis = (start, size, nextStart, nextSize) =>
      Math.abs(nextStart + nextSize / 2 - (start + size / 2)) > size * RECENT_RECENTER_FRACTION ||
      Math.max(size, nextSize) > RECENT_RESIZE_RATIO * Math.min(size, nextSize);
    return changedAxis(current.left, current.widthFraction, next.left, next.widthFraction) ||
      changedAxis(current.top, current.heightFraction, next.top, next.heightFraction);
  }

  function sampleVideo(s) {
    const video = s.video;
    if (isProtected(video)) throw new DOMException('检测到 EME / MediaKeys 保护，已停止读取', 'SecurityError');
    const { widthFraction, heightFraction, left, top } = searchRegion(s);
    const croppedWidth = video.videoWidth * widthFraction;
    const croppedHeight = video.videoHeight * heightFraction;
    const scale = Math.min(1, 640 / Math.max(croppedWidth, croppedHeight));
    const width = Math.max(2, Math.round(croppedWidth * scale));
    const height = Math.max(2, Math.round(croppedHeight * scale));
    if (s.sample.width !== width || s.sample.height !== height) {
      s.sample.width = width;
      s.sample.height = height;
    }
    s.context.drawImage(video, video.videoWidth * left,
      video.videoHeight * top, croppedWidth, croppedHeight, 0, 0, width, height);
    // Reject a tainted source before the frame is sent to an engine.
    s.context.getImageData(0, 0, 1, 1);
  }

  const routes = [
    { mode: 'worker', delegate: 'GPU' },
    { mode: 'worker', delegate: 'CPU' },
    { mode: 'main-thread-fallback', delegate: 'CPU' }
  ];

  function phaseFor(s, name, detail) {
    if (session !== s) return;
    const { mode, delegate } = routes[s.route];
    report.initializationStage = name;
    record('initializationHistory', { stage: name, mode, delegate, ...detail });
    status(mode + ' / ' + delegate + ' · ' + stages[name][0] + '…');
  }

  function failure(s, error, operation) {
    if (s !== session) return;
    const route = routes[s.route];
    const stage = error.stage || (operation === 'frame' ? 'frame' : report.initializationStage);
    const message = safeError(error);
    record('errors', { operation, stage, ...route, message }, 40);
    invalidate(s);
    s.engine?.close();
    s.engine = null;
    s.ready = false;
    report.delegate = null;
    if (s.route + 1 >= routes.length) {
      stopTracking((stages[stage]?.[0] || '跟踪') + '失败：' + message);
      return;
    }
    record('events', { type: 'engine-fallback', from: route, to: routes[s.route + 1], stage });
    s.route++;
    void openEngine(s);
  }

  async function openEngine(s) {
    if (s.route === 0 && tracksMakeup()) s.route = 1;
    s.slowFaceFrames = 0;
    const route = routes[s.route];
    const config = { bases: CDN_BASES, modelUrl: MODEL_URL, delegate: route.delegate };
    report.engineMode = route.mode;
    const setStage = (name, detail) => phaseFor(s, name, detail);
    const revision = s.resetRequested;
    try {
      if (route.mode === 'worker') {
        setStage('bootstrap');
        if (typeof createImageBitmap !== 'function') throw new Error('浏览器缺少 createImageBitmap');
        s.engine = createWorkerEngine(config, setStage, error => failure(s, error, 'worker'));
      } else {
        s.engine = createMainEngine(config, setStage);
      }
      const connections = await s.engine.init();
      if (session !== s) return;
      s.connections = connections;
      s.ready = true;
      if (revision && s.resetDone < revision) {
        s.resetDone = revision;
        countReset(s, revision);
        record('events', { type: 'tracker-reset-ready', revision, newEngine: true });
      }
      report.delegate = route.delegate;
      report.initializationStage = 'ready';
      record('initializationHistory', { stage: 'ready', ...route });
      playbackStatus(s);
      tick(s);
      void resetIfNeeded(s);
    } catch (error) { failure(s, error, 'init'); }
  }

  function playable(s) {
    const video = s.video;
    return session === s && video.isConnected && !video.paused && !video.ended && !video.seeking &&
      !document.hidden && !video.webkitDisplayingFullscreen && video.readyState >= 2;
  }

  function playbackStatus(s) {
    const beauty = makeup.mode === 'beauty';
    if (!beauty && (!s.ready || s.resetting)) return;
    status(s.video.seeking ? '正在跳转，已清除旧画面的效果。' :
      s.video.paused ? '视频已暂停，播放后自动继续。' :
      document.hidden ? '页面在后台，推理已暂停。' :
      s.video.webkitDisplayingFullscreen ? '系统原生视频全屏。退出后可继续追踪。' :
      beauty ? '正在处理当前视频。' : '跟踪器就绪，等待新画面。');
  }

  function clearOverlay() {
    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    setMakeupVisibility(false);
    report.faceCount = 0;
    report.landmarkCounts = [];
    if (session) {
      session.faces = [];
      session.lastResultAt = 0;
      session.faceMotion = null;
    }
  }

  function cancelFrame(s) {
    if (!s.callback) return;
    const { id, videoCallback } = s.callback;
    if (videoCallback) s.video.cancelVideoFrameCallback(id); else cancelAnimationFrame(id);
    s.callback = null;
  }

  function invalidate(s, preserveSearch = false) {
    s.epoch++;
    hidePortrait();
    s.lastSampleAt = -Infinity;
    s.mediaTime = -1;
    s.rateStart = null;
    s.inferenceStamps = [];
    s.renderStamps = [];
    if (!preserveSearch) {
      s.lastFaceRegion = null;
      s.activeFaceRegion = null;
      if (s.search === 'recent') switchSearch(s, 'full', performance.now());
    }
    cancelFrame(s);
    clearOverlay();
    statistics(s);
  }

  function countReset(s, revision) {
    if (revision === s.searchResetRevision) report.detection.searchResets++;
    else report.resetsAfterSeekOrResume++;
  }

  function switchSearch(s, mode, now) {
    s.search = mode;
    s.searchMisses = 0;
    s.activeFaceRegion = mode === 'recent' ? s.lastFaceRegion : null;
    if (s.activeFaceRegion) {
      const { widthFraction, heightFraction } = s.activeFaceRegion;
      report.detection.lastRecentCropPx = [
        Math.round(s.video.videoWidth * widthFraction),
        Math.round(s.video.videoHeight * heightFraction)
      ];
    }
    s.resetRequested++;
    s.searchResetRevision = s.resetRequested;
    if (mode === 'full') s.nextCropAt = now + CROP_RETRY_MS;
    report.detection.currentSearch = mode;
    record('events', { type: 'search-region-change', mode, time: round(s.video.currentTime) });
  }

  async function resetIfNeeded(s) {
    if (s !== session || !tracksFace() || !s.ready || s.inFlight || s.resetting || s.video.seeking ||
        s.resetDone === s.resetRequested || document.hidden) return;
    const revision = s.resetRequested;
    s.resetting = true;
    try {
      await s.engine.reset();
      if (s !== session) return;
      s.resetDone = revision;
      report.initializationStage = 'ready';
      countReset(s, revision);
      record('events', { type: 'tracker-reset-ready', revision });
    } catch (error) {
      s.resetting = false;
      failure(s, error, 'reset');
    } finally {
      if (s === session) {
        s.resetting = false;
        if (s.ready) playbackStatus(s);
        if (s.ready && s.resetDone !== s.resetRequested && s.resetDone === revision) void resetIfNeeded(s);
        tick(s);
      }
    }
  }

  function accept(s, result, sampleTime, sampledAt) {
    const now = performance.now();
    const mode = s.search;
    const { next } = SEARCH_AREAS[mode];
    const { widthFraction, heightFraction, left, top } = searchRegion(s);
    const counts = report.detection[mode];
    counts.frames++;
    if (mode !== 'full') {
      result.faces = result.faces.map(face => face.map(([x, y, z]) =>
        [left + x * widthFraction, top + y * heightFraction, z * widthFraction]));
    }
    const fresh = result.faces[0];
    s.faceMotion = smoothLandmarks(s.faceMotion, fresh, sampleTime, sampledAt, s.video.videoHeight/s.video.videoWidth);
    s.faces = s.faceMotion ? [s.faceMotion.points] : result.faces;
    s.lastResultAt = now;
    s.inferenceStamps.push(now);
    s.latencies.push(result.latency);
    if (s.latencies.length > 300) s.latencies.shift();
    report.completedInferences++;
    report.lastInferenceMs = round(result.latency);
    report.faceCount = result.faces.length;
    report.landmarkCounts = result.faces.map(face => face.length);
    if (report.faceCount) {
      counts.hits++;
      s.lastFaceRegion = recentFaceRegion(fresh, now, s.video);
      report.detection.lastHitVideoTime = round(s.video.currentTime);
      report.detection.consecutiveMisses = 0;
      s.searchMisses = 0;
      report.peakFaceCount = Math.max(report.peakFaceCount, report.faceCount);
      report.lastDetectedLandmarkCounts = report.landmarkCounts;
      if (mode === 'recent' && s.lastFaceRegion && recentCropMoved(s.activeFaceRegion, s.lastFaceRegion)) {
        switchSearch(s, 'recent', now);
      }
    } else {
      report.detection.consecutiveMisses++;
      s.searchMisses++;
      const canRecover = mode !== 'recent' && s.lastFaceRegion && now - s.lastFaceRegion.at <= RECENT_FACE_MS;
      const retryWindowElapsed = mode !== 'recent' || now - s.activeFaceRegion.at >= RECENT_RECOVERY_WINDOW_MS;
      if (canRecover && s.searchMisses >= 2) {
        switchSearch(s, 'recent', now);
        s.lastFaceRegion = null;
      } else if (s.searchMisses >= MISS_LIMIT && retryWindowElapsed && (mode !== 'full' || now >= s.nextCropAt)) {
        if (mode === 'recent') s.lastFaceRegion = null;
        switchSearch(s, next, now);
      }
    }
    drawOverlay();
    status(report.faceCount ? '识别到 ' + report.faceCount + ' 张脸 · ' + report.landmarkCounts.join('、') +
      ' 个关键点' : '暂未检测到人脸，正在' + SEARCH_AREAS[s.search].label + '。');
  }

  async function processFrame(s, now, sampleTime) {
    const epoch = s.epoch;
    const engine = s.engine;
    const sampledAt = performance.now();
    let bitmap;
    s.inFlight = true;
    s.lastSampleAt = now;
    try {
      sampleVideo(s);
      let input = s.sample;
      if (routes[s.route].mode === 'worker') {
        bitmap = await createImageBitmap(s.sample);
        if (!playable(s) || epoch !== s.epoch) return;
        input = bitmap;
      } else {
        await new Promise(resolve => setTimeout(resolve, 0));
        if (!playable(s) || epoch !== s.epoch) return;
      }
      if (isProtected(s.video)) throw new DOMException('视频已启用 EME / MediaKeys 保护', 'SecurityError');
      const result = await engine.frame(input, now);
      if (session !== s) return;
      if (!playable(s) || s.epoch !== epoch || isProtected(s.video)) {
        report.discardedResults++;
        return;
      }
      if (tracksMakeup()) {
        const age = performance.now() - sampledAt;
        s.slowFaceFrames = age > 170 ? s.slowFaceFrames + 1 : 0;
        if (routes[s.route].delegate === 'GPU' && s.slowFaceFrames >= 2) {
          const error = new Error('连续人脸推理过慢，切换 CPU 跟踪');
          error.stage = 'latency';
          failure(s, error, 'frame');
          return;
        }
        if (age > 215) { report.discardedResults++; return; }
      }
      accept(s, result, sampleTime, sampledAt);
    } catch (error) {
      if (session !== s || s.engine !== engine) return;
      if (error.name === 'SecurityError') {
        record('errors', { operation: 'frame', stage: 'pixel-access', message: safeError(error) });
        stopTracking('视频受 DRM 或跨域画布限制，已停止取帧。');
      } else {
        failure(s, error, 'frame');
      }
    } finally {
      bitmap?.close();
      s.inFlight = false;
      void resetIfNeeded(s);
    }
  }

  function tick(s) {
    if (!playable(s) || s.callback) return;
    const video = s.video;
    const videoCallback = typeof video.requestVideoFrameCallback === 'function';
    const onFrame = (now, metadata) => {
      s.callback = null;
      if (!playable(s)) return;
      if (isProtected(video)) {
        record('errors', { operation: 'frame', stage: 'pixel-access', message: '视频启用 EME / MediaKeys' });
        stopTracking('检测到 DRM 保护，已停止取帧。');
        return;
      }
      const mediaTime = metadata?.mediaTime ?? video.currentTime;
      const wearingMakeup = tracksMakeup() && !fullInfo.limitation;
      const interval = wearingMakeup ? Math.min(INTERVAL,
        Math.max(routes[s.route].mode === 'worker' ? 80 : 125, (report.lastInferenceMs ?? 0) * 2)) : INTERVAL;
      const shouldInfer = tracksFace() && s.ready && !s.inFlight && !s.resetting && s.resetDone === s.resetRequested &&
        mediaTime !== s.mediaTime && now - s.lastSampleAt >= interval;
      const quality = metadata ? null : video.getVideoPlaybackQuality?.();
      const presented = metadata?.presentedFrames ??
        (quality && quality.totalVideoFrames - quality.droppedVideoFrames);
      if (Number.isFinite(presented) && s.renderStamps.at(-1)?.[1] !== presented) {
        if (presented < s.renderStamps.at(-1)?.[1]) s.renderStamps = [];
        s.renderStamps.push([now, presented]);
        while (s.renderStamps.length > 1 && s.renderStamps[0][0] < now - 5000) s.renderStamps.shift();
        report.videoRenderFPSSource = metadata ? 'requestVideoFrameCallback.presentedFrames' :
          'getVideoPlaybackQuality.totalVideoFrames-droppedVideoFrames (estimate)';
      }
      if (s.rateStart === null) s.rateStart = now;
      if (tracksMakeup()) {
        try { paintPortraitFrame(s, now, mediaTime); }
        catch (error) {
          if (error.name !== 'SecurityError') s.renderFailed = true;
          portraitFailure(error);
        }
      }
      if (shouldInfer) {
        s.mediaTime = mediaTime;
        void processFrame(s, now, mediaTime);
      }
      tick(s);
    };
    s.callback = {
      videoCallback,
      id: videoCallback ? video.requestVideoFrameCallback(onFrame) : requestAnimationFrame(onFrame)
    };
  }

  function stopTracking(message = '已停止，跟踪资源已释放。') {
    pendingStart = null;
    const s = session;
    if (!s) return;
    summarizeLatencies(s);
    session = null;
    cancelFrame(s);
    s.events.abort();
    s.engine?.close();
    hidePortrait();
    portraitRenderer?.close();
    portraitRenderer = null;
    s.sample.width = 1;
    s.sample.height = 1;
    clearInterval(s.metricsTimer);
    clearOverlay();
    report.stoppedAt = nowISO();
    report.inferenceFPS = 0;
    report.videoRenderFPS = null;
    record('events', { type: 'stopped', message });
    ui.start.disabled = false;
    ui.stop.disabled = true;
    status(message);
    showReport();
  }

  function startTracking() {
    if (session) return;
    if (!selectedVideo?.isConnected) scanVideos();
    const video = selectedVideo;
    if (!video || video.readyState < 2 || !video.videoWidth || video.paused || video.ended || video.seeking) {
      pendingStart = tracksFace() ? video : null;
      status('请先播放所选视频，出现画面后再启动。');
      return;
    }
    pendingStart = null;
    report = newReport();
    report.startedAt = nowISO();
    const sample = document.createElement('canvas');
    const s = {
      video, sample, context: sample.getContext('2d', { alpha: false, willReadFrequently: true }),
      events: new AbortController(), route: 0, epoch: 0, ready: false, lastSampleAt: -Infinity,
      mediaTime: -1, resetRequested: 0, resetDone: 0, faces: [], lastResultAt: 0,
      search: 'full', searchMisses: 0, nextCropAt: 0, lastFaceRegion: null, activeFaceRegion: null,
      latencies: [], inferenceStamps: [], renderStamps: [], rateStart: null
    };
    session = s;
    ui.start.disabled = true;
    ui.stop.disabled = false;
    try { sampleVideo(s); }
    catch (error) {
      record('errors', { operation: 'start', stage: 'pixel-access', message: safeError(error) });
      stopTracking(error.name === 'SecurityError' ? '视频受 DRM 或跨域画布限制，已停止取帧。' :
        '视频取帧失败：' + safeError(error));
      return;
    }
    function on(name, handler) {
      video.addEventListener(name, handler, { signal: s.events.signal });
    }
    function suspend(type) {
      record('events', { type, time: round(video.currentTime) });
      invalidate(s, type === 'waiting');
      playbackStatus(s);
    }
    function resume(type, rebuild = false) {
      record('events', { type, time: round(video.currentTime) });
      if (rebuild) {
        s.search = 'full';
        s.searchMisses = 0;
        s.nextCropAt = 0;
        report.detection.currentSearch = 'full';
        report.detection.consecutiveMisses = 0;
        s.resetRequested++;
        invalidate(s);
      }
      playbackStatus(s);
      void resetIfNeeded(s);
      tick(s);
    }
    on('seeking', () => suspend('seeking'));
    on('seeked', () => resume('seeked', true));
    on('pause', () => suspend('pause'));
    on('ended', () => suspend('ended'));
    on('waiting', () => suspend('waiting'));
    on('playing', () => resume('playing'));
    on('emptied', () => { suspend('emptied'); s.resetRequested++; });
    on('loadeddata', () => resume('loadeddata'));
    on('webkitbeginfullscreen', () => { suspend('native-fullscreen-enter'); syncFullscreen(); });
    on('webkitendfullscreen', () => { syncFullscreen(); resume('native-fullscreen-exit', true); });
    on('webkitpresentationmodechanged', syncFullscreen);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) suspend('page-hidden'); else resume('page-visible', true);
    }, { signal: s.events.signal });
    s.metricsTimer = setInterval(() => {
      if (!video.isConnected) { stopTracking('视频元素已移除，重扫后可选择新视频。'); return; }
      if (isProtected(video)) { stopTracking('检测到 DRM 保护，已停止取帧。'); return; }
      if (makeup.mode !== 'beauty' && s.lastResultAt && performance.now() - s.lastResultAt > 1400) clearOverlay();
      statistics(s);
      if (s.faces.length) drawOverlay();
    }, 500);
    if (tracksFace()) void openEngine(s);
    else playbackStatus(s);
    tick(s);
  }


  function composedParent(node) {
    return node.assignedSlot || node.parentElement || node.getRootNode().host || null;
  }

  function containsVideo(container, video) {
    for (let node = video; node; node = composedParent(node)) {
      if (node === container) return true;
    }
    return false;
  }

  function fullscreenElement() {
    let element = document.fullscreenElement || document.webkitFullscreenElement;
    while (element?.shadowRoot?.fullscreenElement) element = element.shadowRoot.fullscreenElement;
    return element || null;
  }

  function syncFullscreen() {
    const video = selectedVideo;
    const full = fullscreenElement();
    const includesVideo = !!(full && video && containsVideo(full, video));
    const native = !!video?.webkitDisplayingFullscreen || video?.webkitPresentationMode === 'fullscreen' ||
      full?.tagName === 'VIDEO';
    const parent = full && includesVideo && !native ? full : document.documentElement;
    if (host.parentNode !== parent) parent.appendChild(host);
    const next = {
      active: !!full || native,
      element: full?.tagName ?? (native ? 'VIDEO' : null),
      containsSelectedVideo: includesVideo,
      hostInsideFullscreen: !!full && parent === full && !native,
      source: full && full === requestedFullscreen ? 'tracking-button' : (full || native ? 'player' : null),
      limitation: native ? 'native-video-fullscreen' :
        full && !includesVideo ? 'fullscreen-does-not-contain-selected-video' : null
    };
    const changed = next.active !== fullInfo.active || next.element !== fullInfo.element ||
      next.containsSelectedVideo !== fullInfo.containsSelectedVideo ||
      next.hostInsideFullscreen !== fullInfo.hostInsideFullscreen || next.limitation !== fullInfo.limitation;
    if (!changed) next.overlayGeometry = fullInfo.overlayGeometry;
    if (session && changed) {
      record('events', { type: 'fullscreen-change', ...next });
    }
    fullInfo = next;
    if (changed) hidePortrait();
    if (next.active) report.lastFullscreen = { ...next };
    if (!next.active) requestedFullscreen = null;
    ui.fullscreen.textContent = next.active ? '退出网页全屏' : '网页全屏';
    ui.fullscreen.disabled = !video;
    if (changed) {
      ui.fullscreenNote.textContent = next.hostInsideFullscreen ? '' : next.active ?
        '此全屏区域无法同时显示所选视频和网格。退出后可点「网页全屏」。' :
        (report.lastFullscreen?.limitation ? '上次全屏无法显示网格，请改点「网页全屏」。' : '');
    }
    redrawSoon();
  }

  function playerContainer(video) {
    const rect = video.getBoundingClientRect();
    let target = null;
    for (let node = composedParent(video); node && node !== document.body &&
        node !== document.documentElement; node = composedParent(node)) {
      if (!['DIV', 'SECTION', 'ARTICLE', 'MAIN'].includes(node.tagName)) continue;
      const size = node.getBoundingClientRect();
      if (size.width < rect.width * 0.85 || size.height < rect.height * 0.8) continue;
      if (target && (size.width > rect.width * 1.25 || size.height > rect.height * 1.35)) break;
      if (typeof (node.requestFullscreen || node.webkitRequestFullscreen) === 'function') target = node;
    }
    return target || document.documentElement;
  }

  async function togglePlayerFullscreen() {
    const video = selectedVideo;
    if (!video?.isConnected) return;
    try {
      if (fullscreenElement()) {
        const exit = document.exitFullscreen || document.webkitExitFullscreen;
        if (!exit) throw new Error('浏览器没有提供退出全屏接口');
        await exit.call(document);
        return;
      }
      const container = playerContainer(video);
      const enter = container.requestFullscreen || container.webkitRequestFullscreen;
      if (!enter) throw new Error('浏览器没有提供网页全屏接口');
      requestedFullscreen = container;
      await enter.call(container);
      syncFullscreen();
    } catch (error) {
      requestedFullscreen = null;
      ui.fullscreenNote.textContent = '无法进入或退出网页全屏。请检查浏览器或播放器的全屏权限。';
      record('errors', { operation: 'fullscreen', stage: 'fullscreen-request', message: safeError(error) });
    }
  }

  // Computed object-position commonly uses percentages or pixels. Edge offsets
  // can be serialized as calc(100% - Npx); percentages use the leftover space.
  function positionOffset(value, space) {
    if (value === 'left' || value === 'top') return 0;
    if (value === 'right' || value === 'bottom') return space;
    if (value === 'center') return space / 2;
    const simple = /^([+-]?(?:\d+\.?\d*|\.\d+))(%|px)$/.exec(value);
    if (simple) return Number(simple[1]) * (simple[2] === '%' ? space / 100 : 1);
    const calc = /^calc\((.+) ([+-]) (.+)\)$/.exec(value);
    if (calc) return positionOffset(calc[1], space) + (calc[2] === '-' ? -1 : 1) * positionOffset(calc[3], space);
    return NaN;
  }

  function axesAligned(video) {
    for (let node = video; node; node = composedParent(node)) {
      const style = getComputedStyle(node);
      if (style.rotate !== 'none' || (style.scale !== 'none' && style.scale.split(/\s+/).some(value => Number(value) <= 0))) return false;
      if (style.transform === 'none') continue;
      const matrix = new DOMMatrixReadOnly(style.transform);
      if (!matrix.is2D || matrix.b || matrix.c || matrix.a <= 0 || matrix.d <= 0) return false;
    }
    return true;
  }

  function videoGeometry(video) {
    const rect = video.getBoundingClientRect();
    const style = getComputedStyle(video);
    if (!video.offsetWidth || !video.offsetHeight || !video.videoWidth || !video.videoHeight ||
        style.visibility !== 'visible' || !axesAligned(video)) return null;
    const sx = rect.width / video.offsetWidth, sy = rect.height / video.offsetHeight;
    const px = value => parseFloat(value) || 0;
    const left = px(style.paddingLeft) + px(style.borderLeftWidth);
    const top = px(style.paddingTop) + px(style.borderTopWidth);
    const width = video.offsetWidth - left - px(style.paddingRight) - px(style.borderRightWidth);
    const height = video.offsetHeight - top - px(style.paddingBottom) - px(style.borderBottomWidth);
    if (width <= 0 || height <= 0 || sx <= 0 || sy <= 0) return null;
    let ow = width, oh = height;
    if (style.objectFit !== 'fill') {
      const xScale = width / video.videoWidth, yScale = height / video.videoHeight;
      const fit = style.objectFit === 'cover' ? Math.max(xScale, yScale) :
        style.objectFit === 'none' ? 1 : Math.min(xScale, yScale, style.objectFit === 'scale-down' ? 1 : Infinity);
      ow = video.videoWidth * fit;
      oh = video.videoHeight * fit;
    }
    const parts = style.objectPosition.match(/calc\([^)]*\)|\S+/g) || [];
    let [x, y = 'center'] = parts;
    if (parts.length === 4) {
      const edge = (name, offset, space) => name === 'right' || name === 'bottom' ?
        space - positionOffset(offset, space) : positionOffset(offset, space);
      x = edge(parts[0], parts[1], width - ow);
      y = edge(parts[2], parts[3], height - oh);
    } else if (parts.length <= 2) {
      if (x === 'top' || x === 'bottom') [x, y] = [y, x];
      x = positionOffset(x, width - ow);
      y = positionOffset(y, height - oh);
    } else return null;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    const portal = host.getBoundingClientRect();
    const hx = portal.width / host.clientWidth || 1, hy = portal.height / host.clientHeight || 1;
    return {
      left: (rect.left + left * sx - portal.left) / hx,
      top: (rect.top + top * sy - portal.top) / hy,
      width: width * sx / hx, height: height * sy / hy,
      x: x * sx / hx, y: y * sy / hy, ow: ow * sx / hx, oh: oh * sy / hy
    };
  }

  function setMakeupVisibility(visible) {
    report.makeup.visible = visible;
  }

  let portraitRenderer, portraitContextLost = false;
  function hidePortrait() {
    if (ui?.portrait) ui.portrait.hidden = true;
    if (!report) return;
    Object.assign(report.portrait, { skin:false, slim:false, lips:false, blush:false, eye:false, eyes:false, chin:false, mid:false });
    setMakeupVisibility(false);
  }

  function portraitFailure(error) {
    hidePortrait();
    if (error.name === 'SecurityError') {
      record('errors', { operation:'portrait', stage:'pixel-access', message:safeError(error) });
      stopTracking('视频受 DRM 或跨域画布限制，已停止取帧。');
      return;
    }
    report.portrait.stage = 'error';
    status('美颜渲染暂不可用：' + safeError(error));
    record('errors', { operation:'portrait', stage:'render', message:safeError(error) });
  }

  function smoothLandmarks(previous, raw, mediaTime, now, aspect) {
    if (!raw || raw.length !== 478 || !raw.every(point => point.every(Number.isFinite))) return null;
    const span = Math.hypot(raw[33][0] - raw[263][0], (raw[33][1] - raw[263][1]) * aspect);
    if (span < .012) return null;
    const dt = mediaTime - (previous?.mediaTime ?? mediaTime);
    const dx = previous ? raw[1][0] - previous.raw[1][0] : 0;
    const dy = previous ? raw[1][1] - previous.raw[1][1] : 0;
    const distance = Math.hypot(dx, dy * aspect);
    if (!previous || dt <= 0 || dt > .38 || distance > span * .72 ||
        Math.abs(Math.log(span / previous.span)) > .40) {
      return { raw, points:raw, span, mediaTime, now, dx:0, dy:0, speed:0, mouthSpeed:0, eyeSpeed:0 };
    }
    const speed = distance / (span * dt);
    const points = raw.map(([x,y,z], i) => {
      const [px,py,pz] = previous.points[i], [rx,ry] = previous.raw[i];
      // Local motion raises the cutoff independently for eyelids and the moving mouth.
      const travel = Math.hypot(x - rx, (y - ry) * aspect) / (span * dt);
      const cutoff = 1.8 + Math.min(27, 4.8 * Math.max(speed, travel));
      const alpha = 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
      return [px + (x-px)*alpha, py + (y-py)*alpha, pz + (z-pz)*alpha];
    });
    const mouthTravel = [13,14,61,291].map(id => {
      const x = raw[id][0] - previous.raw[id][0] - dx;
      const y = raw[id][1] - previous.raw[id][1] - dy;
      return Math.hypot(x, y*aspect);
    });
    const mouthSpeed = Math.max(...mouthTravel)/(span*dt);
    const eyeSpeed = Math.max(...[159,145,386,374].map(id=>Math.hypot(
      raw[id][0]-previous.raw[id][0]-dx,(raw[id][1]-previous.raw[id][1]-dy)*aspect)))/(span*dt);
    return { raw, points, span, mediaTime, now, dx:dx/dt, dy:dy/dt, speed, mouthSpeed, eyeSpeed };
  }

  function faceRegions(s, mediaTime, now) {
    const state = s.faceMotion;
    if (!state) return null;
    const age = mediaTime - state.mediaTime;
    const window = state.speed > 3 ? .130 : .215;
    if (age < -.025 || age >= window || now - state.now > 255) return null;
    const aspect = s.video.videoHeight / s.video.videoWidth;
    if (!aspect) return null;
    const dx = Math.max(-state.span*.09, Math.min(state.span*.09, state.dx * Math.min(.04, Math.max(0, age))));
    const dy = Math.max(-state.span*.09/aspect, Math.min(state.span*.09/aspect, state.dy * Math.min(.04, Math.max(0, age))));
    if (!state.mask) state.mask = faceMaskGeometry(state, aspect);
    if (!state.mask) return null;
    const yaw = Math.min(Math.abs(state.raw[1][0]-state.raw[33][0]), Math.abs(state.raw[263][0]-state.raw[1][0])) / state.span;
    const fade = Math.max(0, Math.min(1, (window-age)/.060));
    const lipWindow=state.mouthSpeed>1.35 || state.speed>2.6 ? .112 : window;
    const eyeWindow=state.eyeSpeed>.90 || state.speed>2.2 ? .078 : .155;
    const shapeTrust=fade*Math.min(1,Math.max(0,(yaw-.16)*5))*Math.max(.25,1-state.speed*.15);
    const jawOpening=Math.hypot(state.raw[13][0]-state.raw[14][0],(state.raw[13][1]-state.raw[14][1])*aspect)/state.span;
    const mouthCalm=Math.max(0,1-state.mouthSpeed*.56);
    return { mask:state.mask, shift:[dx,dy*aspect], fade,
      shapeTrust,
      chinTrust:shapeTrust*Math.max(0,1-state.speed*.28)*Math.min(1,Math.max(0,(.24-jawOpening)/.17))*mouthCalm,
      midTrust:fade*Math.min(1,Math.max(0,(yaw-.13)*5.3))*(.65+.35*mouthCalm),
      lipTrust:Math.min(1,Math.max(0,(yaw-.12)*6))*Math.max(0,Math.min(1,(lipWindow-age)/.085)),
      eyeTrust:Math.min(1,Math.max(0,(yaw-.19)*5.8))*Math.max(0,Math.min(1,(eyeWindow-age)/.080)) };
  }

  function faceMaskGeometry(state, aspect) {
    const metric = id => [state.points[id][0],state.points[id][1]*aspect];
    const nodes = {}, coordinates = [], bounds = [];
    for (const [key, ids] of Object.entries(FACE_MASK_LOOPS)) {
      const points = ids.map(metric);
      if (!points.every(([x,y]) => x >= -.015 && x <= 1.015 && y >= -.015 && y <= aspect+.015)) return null;
      nodes[key] = points;
      for (const point of points) coordinates.push(...point);
      const xs=points.map(([x])=>x), ys=points.map(([,y])=>y);
      bounds.push(Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys));
    }
    const xs = nodes.oval.map(([x])=>x), ys = nodes.oval.map(([,y])=>y);
    const padding = state.span * .33;
    const x = Math.max(0, Math.min(...xs)-padding), y = Math.max(0, Math.min(...ys)-padding);
    const roof = Math.min(aspect, Math.max(...ys)+padding), right = Math.min(1, Math.max(...xs)+padding);
    if (right-x < .024 || roof-y < .021) return null;
    const cheekA = metric(205), cheekB = metric(425);
    const [ax,ay] = metric(33), [bx,by] = metric(263);
    const avg = (...ids) => ids.map(metric).reduce(([x,y],[a,b])=>[x+a/ids.length,y+b/ids.length],[0,0]);
    const handle = (ids,corner,radius) => {
      const [x,y]=avg(...ids), [lx,ly]=metric(corner);
      return [x,y,Math.min(state.span*radius,Math.hypot(x-lx,y-ly)*.78),0];
    };
    const handles = new Float32Array([
      ...handle([234,93,132],61,.42), ...handle([58,172,136,150],61,.43),
      ...handle([454,323,361],291,.42), ...handle([288,397,365,379],291,.43)
    ]);
    const chinHandle = (ids, side) => {
      const [x,y]=avg(...ids);
      const clearance=Math.min(...[17,61,291,84,314].map(id=>{
        const [a,b]=metric(id);
        return Math.hypot(x-a,y-b);
      }));
      return [x,y,Math.min(state.span*DETAIL.chinRadius,clearance*.67),side];
    };
    const chinHandles=new Float32Array([
      ...chinHandle([152],0), ...chinHandle([148,176],-1), ...chinHandle([377,400],1)
    ]);
    const axis=[(bx-ax)/state.span,(by-ay)/state.span];
    const foldPosition=(id,outward)=>{
      const [x,y]=metric(id);
      return [x+outward*axis[0]*state.span,y+outward*axis[1]*state.span];
    };
    const folds=new Float32Array([
      ...foldPosition(98,-.10),...foldPosition(61,-.12),...foldPosition(327,.10),...foldPosition(291,.12)
    ]);
    const lights = new Float32Array([...metric(168),...metric(1),...avg(10,151),...metric(152),...avg(50,101),...avg(280,330)]);
    const mouth = new Float32Array([...avg(13,14),...avg(14,17)]);
    const eyeHandle = (shape, iris, top, bottom, boundIndex) => {
      const corners=[shape[0],shape[8]], width=Math.hypot(corners[1][0]-corners[0][0],corners[1][1]-corners[0][1]);
      const outer=metric(iris), [l,t,r,b]=bounds.slice(boundIndex,boundIndex+4);
      const x=(corners[0][0]+corners[1][0])/2, y=(metric(top)[1]+metric(bottom)[1])/2;
      const center=outer[0]>=l && outer[0]<=r && outer[1]>=t && outer[1]<=b ? outer : [x,y];
      const opening=Math.hypot(metric(top)[0]-metric(bottom)[0],metric(top)[1]-metric(bottom)[1])/Math.max(.001,width);
      const visible=Math.max(0,Math.min(1,(opening-.10)*7.5));
      return [...center,Math.min(state.span*.315,width*.88),visible];
    };
    const eyeHandles=new Float32Array([...eyeHandle(nodes.eyeA,468,159,145,4),...eyeHandle(nodes.eyeB,473,386,374,8)]);
    const details=new Float32Array([...metric(6),...metric(4),...metric(0),...metric(98),...metric(327),...metric(1)]);
    return { coordinates: new Float32Array(coordinates), bounds:new Float32Array(bounds), roi: [x,y,right-x,roof-y],
      cheeks:[...cheekA,...cheekB], axis,
      handles, chinHandles, folds, lights, mouth, eyeHandles, details, eyeLines:new Float32Array([...nodes.eyeA.flat(),...nodes.eyeB.flat()]),
      eyeBoxes:new Float32Array(bounds.slice(4,12)), span:state.span, motionPad:Math.min(.055,state.speed*.008) };
  }

  function paintPortraitFrame(s, now, mediaTime) {
    if (s.renderFailed || portraitContextLost || fullInfo.limitation || !playable(s) || isProtected(s.video)) { hidePortrait(); return; }
    const face = faceRegions(s, mediaTime, now);
    const geometry = face && videoGeometry(s.video);
    if (!geometry || !controlsForRetouch.some(key=>makeup[key]>0)) { hidePortrait(); return; }
    portraitRenderer ||= createPortraitRenderer(ui.portrait);
    const started = performance.now();
    portraitRenderer.draw(s.video, geometry, face, makeup);
    report.portrait.renderMs = round(performance.now() - started);
    report.portrait.stage = 'ready';
    report.portrait.skin = !!(makeup.bright || makeup.smooth);
    report.portrait.slim = !!(makeup.slim && face.shapeTrust > .01);
    report.portrait.lips = !!(makeup.lipstick && face.lipTrust > .02);
    report.portrait.blush = !!makeup.blush;
    report.portrait.eye = !!(makeup.eye && face.eyeTrust>.04);
    report.portrait.eyes = !!(makeup.eyes && face.eyeTrust>.04 && Math.max(face.mask.eyeHandles[3],face.mask.eyeHandles[7])>.05);
    report.portrait.chin = !!(makeup.chin && face.chinTrust>.01);
    report.portrait.mid = !!(makeup.mid && face.midTrust>.01);
    setMakeupVisibility(report.portrait.lips || report.portrait.blush || report.portrait.eye);
    ui.portrait.hidden = false;
    fullInfo.overlayGeometry = 'mapped';
    if (fullInfo.active) report.lastFullscreen = { ...fullInfo };
  }

  function createPortraitRenderer(canvas) {
    const gl = canvas.getContext('webgl2', { alpha:true, antialias:false, premultipliedAlpha:false, depth:false });
    if (!gl) throw new Error('浏览器未提供 WebGL 2');
    const vertex = `#version 300 es
      out vec2 uv;
      void main() {
        vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
        gl_Position=vec4(p*2.-1.,0.,1.); uv=vec2(p.x,1.-p.y);
      }`;
    let pointCount = 0;
    const distances = Object.entries(FACE_MASK_LOOPS).map(([key, ids], index) => {
      const expression = `float ${key}=boundary(p,${pointCount},${ids.length},${index});`;
      pointCount += ids.length;
      return expression;
    });
    const maskCode = `#version 300 es
      precision highp float;
      in vec2 uv;
      out vec4 color;
      uniform vec2 points[${pointCount}], eyeAxis;
      uniform vec4 shapeBounds[${distances.length}];
      uniform vec4 roi, cheeks;
      uniform float span, pad;
      float boundary(vec2 p,int start,int count,int shape) {
        vec4 bounds=shapeBounds[shape];
        float guard=.32*span;
        if(any(lessThan(p,bounds.xy-guard)) || any(greaterThan(p,bounds.zw+guard))) return -guard;
        float nearest=1.; bool inside=false;
        vec2 a=points[start+count-1];
        for(int i=0;i<36;i++) {
          if(i>=count) break;
          vec2 b=points[start+i], edge=b-a, q=p-a;
          vec2 delta=q-edge*clamp(dot(q,edge)/max(dot(edge,edge),1e-9),0.,1.);
          nearest=min(nearest,dot(delta,delta));
          if((a.y>p.y)!=(b.y>p.y)) {
            if(p.x<a.x+(p.y-a.y)*edge.x/edge.y) inside=!inside;
          }
          a=b;
        }
        return (inside?1.:-1.)*sqrt(nearest);
      }
      float cheek(vec2 p,vec2 center,vec2 size) {
        vec2 d=p-center, axis=normalize(eyeAxis+vec2(1e-5,0.));
        vec2 q=vec2(dot(d,axis),dot(d,vec2(-axis.y,axis.x)))/(size*span);
        float r=dot(q,q);
        return (.74*exp(-2.1*r)+.26*exp(-.92*r))*(1.-smoothstep(1.35,2.55,r));
      }
      void main() {
        vec2 p=roi.xy+uv*roi.zw;
        ${distances[0]}
        if(oval<=0.) { color=vec4(0.); return; }
        ${distances.slice(1).join('\n')}
        float face=smoothstep(.011*span,.39*span,oval);
        float eyes=min(-eyeA,-eyeB), brows=min(-browA,-browB), nose=min(-noseA,-noseB);
        float guards=smoothstep((.076+pad)*span,(.179+pad)*span,eyes)
          *smoothstep(.043*span,.133*span,brows)*smoothstep(.063*span,.150*span,nose);
        float skin=face*guards*smoothstep(.025*span,.123*span,-lips);
        vec2 horizontal=normalize(eyeAxis+vec2(1e-5,0.)), vertical=vec2(-horizontal.y,horizontal.x);
        float blush=max(cheek(p,cheeks.xy-(horizontal*.105+vertical*.068)*span,vec2(.71,.48)),
          cheek(p,cheeks.zw+(horizontal*.105-vertical*.068)*span,vec2(.71,.48)))*skin;
        float tint=face*guards*smoothstep(.004*span,.024*span,lips)*smoothstep(.006*span,.028*span,-mouth);
        float brow=smoothstep(.003*span,.036*span,max(browA,browB))*face;
        color=vec4(skin,blush,tint,brow);
      }`;
    const compositeCode = `#version 300 es
      precision highp float;
      in vec2 uv;
      out vec4 color;
      uniform sampler2D videoTex, maskTex;
      uniform vec4 crop, roi, handles[4], chinHandles[3], folds[2], lights[3], lipLine, eyeHandles[2], eyeBoxes[2], detailPoints[3];
      uniform vec2 pix, faceShift, faceAxis, skinLevels;
      uniform vec2 chinCoefficients;
      uniform vec2 eyeLines[32];
      uniform vec3 cheekTint, lipTint, grade, mixLevel;
      uniform vec4 eyeWidths;
      uniform vec3 eyeOpacity, eyeTint, underTint, browTint, highlightTint, contourTint;
      uniform float faceSpan, slim, gloss;
      uniform float eyeLevel, eyeZoom, browOpacity, highlightOpacity, contourOpacity, chinLevel, midLevel;
      uniform vec3 midCoefficients;
      float lum(vec3 c) { return dot(c,vec3(.2126,.7152,.0722)); }
      float baseLuma(vec2 p,vec2 local,float y,float radius) {
        float sum=y, weights=1.;
        vec2 stepUV=pix*radius;
        vec2 stepMask=vec2(stepUV.x,stepUV.y*pix.x/pix.y)/max(roi.zw,vec2(.001));
        for(int i=0;i<4;i++) {
          vec2 dir=i==0?vec2(1.,0.):i==1?vec2(-1.,0.):i==2?vec2(0.,1.):vec2(0.,-1.);
          vec2 sampleMask=local+dir*stepMask;
          float sampleY=lum(texture(videoTex,p+dir*stepUV).rgb);
          float neighbor=texture(maskTex,vec2(sampleMask.x,1.-sampleMask.y)).r;
          float w=(1.-smoothstep(.022,.110,abs(y-sampleY)))*smoothstep(.12,.57,neighbor);
          sum+=w*sampleY; weights+=w;
        }
        return sum/weights;
      }
      float falloff(vec2 p,vec4 handle) {
        return 1.-smoothstep(0.,1.,length(p-handle.xy)/max(.0001,handle.z));
      }
      vec2 warpFace(vec2 p,vec2 axis) {
        vec2 q=p;
        for(int i=0;i<4;i++) {
          vec4 h=handles[i];
          float side=i<2?-1.:1.;
          q+=axis*side*h.z*(i==0||i==2?.23:.42)*slim*falloff(q,h);
        }
        return q;
      }
      vec2 warpChin(vec2 p,vec2 axis) {
        vec2 vertical=vec2(-axis.y,axis.x), offset=vec2(0.);
        float total=0.;
        for(int i=0;i<3;i++) {
          vec4 h=chinHandles[i];
          float weight=h.z>pix.x*2.?falloff(p,h):0.;
          vec2 direction=axis*h.w*chinCoefficients.y+vertical*chinCoefficients.x*(i==0?1.:.28);
          offset+=direction*h.z*weight;
          total+=weight;
        }
        return p+offset*chinLevel/max(1.,total);
      }
      float glow(vec2 p,vec2 center,vec2 size,vec2 axis) {
        vec2 d=p-center;
        vec2 v=vec2(dot(d,axis),dot(d,vec2(-axis.y,axis.x)))/max(vec2(.0001),size*faceSpan);
        return exp(-1.8*dot(v,v))*(1.-smoothstep(1.1,2.6,dot(v,v)));
      }
      vec3 colorWash(vec3 base,vec3 tint,float chroma,float lift) {
        float y=lum(base);
        float paper=y+lift*(1.-y);
        vec3 pigment=clamp(vec3(paper)+(tint-vec3(lum(tint)))*chroma,0.,1.);
        return mix(base,pigment,.82);
      }
      vec2 toSegment(vec2 p,vec2 a,vec2 b) {
        vec2 edge=b-a;
        return p-a-edge*clamp(dot(p-a,edge)/max(1e-9,dot(edge,edge)),0.,1.);
      }
      float foldMask(vec2 p,vec4 stroke) {
        vec2 direction=stroke.zw-stroke.xy;
        float position=dot(p-stroke.xy,direction)/max(1e-9,dot(direction,direction));
        float distance=length(toSegment(p,stroke.xy,stroke.zw));
        float width=max(pix.x*2.,faceSpan*midCoefficients.x);
        return (1.-smoothstep(width*.22,width,distance))*smoothstep(.10,.31,position)*(1.-smoothstep(.68,.92,position));
      }
      vec2 lidDistance(vec2 p,int start,int first,vec2 vertical) {
        float distance2=1.; float opposite=0.;
        for(int i=0;i<8;i++) {
          int index=first+i;
          vec2 d=toSegment(p,eyeLines[start+index],eyeLines[start+(index+1)%16]);
          float d2=dot(d,d);
          if(d2<distance2) { distance2=d2; opposite=dot(d,vertical); }
        }
        return vec2(sqrt(distance2),opposite)/pix.x;
      }
      bool inEye(vec2 p,int base) {
        bool inside=false;
        vec2 a=eyeLines[base+15];
        for(int i=0;i<16;i++) {
          vec2 b=eyeLines[base+i];
          if((a.y>p.y)!=(b.y>p.y)) {
            if(p.x<a.x+(p.y-a.y)*(b.x-a.x)/(b.y-a.y)) inside=!inside;
          }
          a=b;
        }
        return inside;
      }
      vec3 eyeDetail(vec2 p,vec2 axis) {
        vec3 result=vec3(0.);
        vec2 vertical=vec2(-axis.y,axis.x);
        float reach=(eyeWidths.z+eyeWidths.w+2.)*pix.x;
        for(int i=0;i<2;i++) {
          vec4 box=eyeBoxes[i];
          float aperture=eyeHandles[i].w;
          int base=i*16;
          if(aperture<=.01 || any(lessThan(p,box.xy-reach)) || any(greaterThan(p,box.zw+reach)) || inEye(p,base)) continue;
          vec2 upper=lidDistance(p,base,0,vertical), lower=lidDistance(p,base,8,vertical);
          float line=(1.-smoothstep(eyeWidths.x*.43,eyeWidths.x,upper.x))*smoothstep(.08,.46,-upper.y);
          vec2 corner=eyeLines[base], outward=axis*(i==0?-1.:1.);
          float tailSize=min(eyeWidths.y,faceSpan/pix.x*.04)*pix.x;
          vec2 tip=corner+tailSize*outward-vertical*pix.x*.70;
          vec2 tailDelta=toSegment(p,corner,tip);
          float outwardTravel=dot(p-corner,outward)/max(tailSize,1e-6);
          float tail=(1.-smoothstep(.18,eyeWidths.x*.65,length(tailDelta)/pix.x))*
            smoothstep(.025,.26,outwardTravel)*(1.-smoothstep(.60,1.02,outwardTravel));
          float band=(1.-smoothstep(.48,eyeWidths.w*.5,abs(lower.x-eyeWidths.z)))*smoothstep(1.7,2.9,lower.y);
          float width=max(1e-5,length(eyeLines[base+8]-corner));
          float along=dot(p-corner,normalize(eyeLines[base+8]-corner))/width;
          band*=smoothstep(.07,.23,along)*(1.-smoothstep(.78,.94,along));
          float shadow=(1.-smoothstep(.35,1.40,abs(lower.x-eyeWidths.z-1.5)))*smoothstep(3.,4.1,lower.y);
          result=max(result,vec3(max(line,.82*tail),band,shadow*band+shadow*.22)*aperture);
        }
        return result;
      }
      void main() {
        vec2 p=crop.xy+uv*crop.zw;
        if(any(lessThan(p,vec2(0.)))||any(greaterThan(p,vec2(1.)))) { color=vec4(0.); return; }
        float aspect=pix.x/pix.y;
        vec2 aspectScale=vec2(1.,aspect);
        vec2 faceQ=p*aspectScale-faceShift;
        vec2 axis=normalize(faceAxis+vec2(.000001,0.));
        vec2 sourcePoint=slim>.001?warpFace(faceQ,axis):faceQ;
        if(chinLevel>.001) sourcePoint=warpChin(sourcePoint,axis);
        if(eyeZoom>.001) for(int i=0;i<2;i++) {
          vec4 eye=eyeHandles[i];
          sourcePoint-=(sourcePoint-eye.xy)*eyeZoom*eye.w*falloff(sourcePoint,eye);
        }
        vec2 shift=sourcePoint-faceQ;
        vec2 q=p+shift/aspectScale;
        faceQ=sourcePoint;
        vec2 local=(faceQ-roi.xy)/max(roi.zw,vec2(.001));
        vec4 coverage=vec4(0.);
        if(all(greaterThan(local,vec2(0.))) && all(lessThan(local,vec2(1.))))
          coverage=texture(maskTex,vec2(local.x,1.-local.y));
        vec3 mask=coverage.rgb*mixLevel;
        vec3 eyeMask=eyeLevel>.001?eyeDetail(faceQ,axis)*eyeOpacity*eyeLevel:vec3(0.);
        float browMask=coverage.a*browOpacity*eyeLevel;
        float detailAlpha=dot(eyeMask,vec3(1.))+browMask;
        float warpAlpha=smoothstep(.000035,.00020,length(shift));
        if(dot(mask,vec3(1.))+detailAlpha<.001 && warpAlpha<=0.) { color=vec4(0.); return; }
        vec3 src=texture(videoTex,q).rgb;
        float y=lum(src);
        float skinGuard=mix(.57,1.,smoothstep(-.052,.070,src.r-src.b))*smoothstep(.022,.128,y);
        mask.r*=skinGuard;
        mask.g*=mix(.59,1.,smoothstep(.045,.40,y));
        // Guard bright, nearly neutral teeth in addition to the geometric inner-mouth mask.
        float chroma=max(src.r,max(src.g,src.b))-min(src.r,min(src.g,src.b));
        float tooth=(1.-smoothstep(.025,.155,chroma))*smoothstep(.56,.79,y);
        mask.b*=smoothstep(.042,.21,y)*(1.-tooth);
        vec3 delta=vec3(0.);
        if(mask.r>.001) {
          float medium=0.;
          float mid=midLevel>.001?max(foldMask(faceQ,folds[0]),foldMask(faceQ,folds[1]))*midLevel:0.;
          float scale=clamp(faceSpan/pix.x*.047,2.2,8.5);
          float wide=y;
          if(skinLevels.y>.001 || mid>.001) wide=baseLuma(q,local,y,scale*2.8);
          if(skinLevels.y>.001) {
            float fine=baseLuma(q,local,y,scale);
            float retain=1.-smoothstep(.038,.126,abs(y-wide));
            medium=clamp(.72*(wide-fine)+.78*(fine-y),-.074,.090)*grade.z*skinLevels.y*retain;
          }
          float lift=grade.x*smoothstep(.025,.22,y)*(1.-smoothstep(.57,.91,y))*(1.-y);
          vec3 cream=mix(src,vec3(y),grade.y*(1.-smoothstep(.50,.88,y)))-src;
          float shine=max(glow(faceQ,lights[1].xy,vec2(.49,.36),axis),
            glow(faceQ,mix(lights[0].xy,lights[0].zw,.40),vec2(.13,.40),axis));
          shine=max(shine,.72*max(glow(faceQ,lights[2].xy,vec2(.28,.22),axis),
            glow(faceQ,lights[2].zw,vec2(.28,.22),axis)));
          float light=.092*shine*(1.-y)*(1.-smoothstep(.64,.94,y));
          delta+=mask.r*(skinLevels.x*(vec3(lift+light)*vec3(1.027,1.014,1.037)+cream)+vec3(medium));
          if(mid>.001) {
            float edge=1.-smoothstep(.035,.125,abs(wide-y));
            float shade=smoothstep(.095,.25,y)*(1.-smoothstep(.56,.80,y));
            float leveling=midCoefficients.y*clamp(wide-y,-.028,.063)*edge;
            float softLift=midCoefficients.z*shade*(1.-y)*(.42+.58*smoothstep(.004,.06,wide-y));
            delta+=vec3(mask.r*mid*(leveling+softLift));
          }
          vec2 vertical=vec2(-axis.y,axis.x);
          float bridge=1.-smoothstep(.009*faceSpan,.076*faceSpan,length(toSegment(faceQ,detailPoints[0].xy,detailPoints[0].zw)));
          float tip=glow(faceQ,detailPoints[0].zw-vertical*.014*faceSpan,vec2(.106,.091),axis);
          float cupid=glow(faceQ,detailPoints[1].xy-vertical*faceSpan*.050,vec2(.13,.049),axis);
          float apple=max(glow(faceQ,lights[2].xy,vec2(.22,.15),axis),glow(faceQ,lights[2].zw,vec2(.22,.15),axis));
          float glint=max(max(.52*bridge,tip),max(.59*cupid,.73*apple));
          float sideA=glow(faceQ,detailPoints[1].zw-axis*.045*faceSpan,vec2(.083,.114),axis);
          float sideB=glow(faceQ,detailPoints[2].xy+axis*.045*faceSpan,vec2(.083,.114),axis);
          float nostrilGuard=smoothstep(.13,.33,y);
          delta+=mask.r*skinLevels.x*highlightOpacity*glint*(1.-src)*highlightTint*(1.-smoothstep(.69,.97,y));
          delta+=mask.r*skinLevels.x*contourOpacity*max(sideA,sideB)*nostrilGuard*
            clamp(contourTint-src,vec3(-.23),vec3(.0));
        }
        delta+=mask.g*(colorWash(src,cheekTint,.58,.006)-src);
        if(mask.b>.001) {
          float inner=glow(faceQ,lipLine.xy,vec2(.37,.18),axis);
          float shine=glow(faceQ,lipLine.zw,vec2(.21,.045),axis)*gloss;
          delta+=mask.b*((.58+.42*inner)*(colorWash(src,lipTint,1.19,.009)-src)+shine*vec3(.63,.47,.50)*(1.-y));
        }
        delta+=eyeMask.r*clamp(eyeTint-src,vec3(-.18),vec3(0.))*smoothstep(.055,.18,y);
        delta+=eyeMask.g*(1.-src)*underTint*(1.-smoothstep(.72,.95,y));
        delta-=eyeMask.b*vec3(.36,.33,.29);
        float hair=1.-smoothstep(.33,.64,y);
        delta+=browMask*hair*clamp(browTint-src,vec3(-.19),vec3(.016));
        // Pixels affected by UV sampling are replaced so the original cannot show a second contour.
        float alpha=max(warpAlpha,min(.85,dot(mask,vec3(1.))+detailAlpha));
        if(alpha<.003) { color=vec4(0.); return; }
        color=vec4(clamp(src+delta/alpha,0.,1.),alpha);
      }`;

    function program(fragment, names) {
      const linked = gl.createProgram();
      for (const [kind, source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
        const shader = gl.createShader(kind);
        gl.shaderSource(shader,source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
        gl.attachShader(linked,shader);
        gl.deleteShader(shader);
      }
      gl.linkProgram(linked);
      if (!gl.getProgramParameter(linked,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(linked));
      return { linked, uniforms:Object.fromEntries(names.map(name=>[name,gl.getUniformLocation(linked,name)])) };
    }
    function bind(unit, texture) {
      gl.activeTexture(gl.TEXTURE0+unit);
      gl.bindTexture(gl.TEXTURE_2D,texture);
    }
    function texture(unit) {
      const value=gl.createTexture();
      bind(unit,value);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      return value;
    }
    const mask = program(maskCode,['points[0]','shapeBounds[0]','eyeAxis','roi','cheeks','span','pad']);
    const render = program(compositeCode,['videoTex','maskTex','crop','roi','mixLevel','pix','faceAxis',
      'cheekTint','lipTint','grade','faceSpan','faceShift',
      'slim','handles[0]','lights[0]','lipLine','gloss','skinLevels','eyeLines[0]','eyeHandles[0]','eyeBoxes[0]',
      'detailPoints[0]','eyeWidths','eyeOpacity','eyeTint','underTint','browTint','highlightTint','contourTint',
      'eyeLevel','eyeZoom','browOpacity','highlightOpacity','contourOpacity','chinHandles[0]','folds[0]',
      'chinCoefficients','midCoefficients','chinLevel','midLevel']);
    const videoTex=texture(0), maskTex=texture(1), fbo=gl.createFramebuffer();
    const maskEdge=128;
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,maskEdge,maskEdge,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
    gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,maskTex,0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) throw new Error('无法创建美颜遮罩缓冲');
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    gl.useProgram(render.linked);
    const u=render.uniforms, m=mask.uniforms;
    gl.uniform1i(u.videoTex,0);
    gl.uniform1i(u.maskTex,1);
    gl.uniform3f(u.grade,RETOUCH.lift,RETOUCH.cream,RETOUCH.smooth);
    gl.uniform3fv(u.cheekTint,RETOUCH.cheekColor.map(v=>v/255));
    gl.uniform3fv(u.lipTint,RETOUCH.lipColor.map(v=>v/255));
    gl.uniform1f(u.gloss,RETOUCH.gloss);
    gl.uniform4f(u.eyeWidths,DETAIL.linerWidthPx,DETAIL.wingLengthPx,DETAIL.underEyeOffsetPx,DETAIL.underEyeWidthPx);
    gl.uniform3f(u.eyeOpacity,DETAIL.linerAlpha,DETAIL.underEyeAlpha,DETAIL.underEyeShade);
    gl.uniform3fv(u.eyeTint,DETAIL.linerColor.map(v=>v/255));
    gl.uniform3fv(u.underTint,DETAIL.underEyeColor.map(v=>v/255));
    gl.uniform3fv(u.browTint,DETAIL.browColor.map(v=>v/255));
    gl.uniform3fv(u.highlightTint,DETAIL.highlightColor.map(v=>v/255));
    gl.uniform3fv(u.contourTint,DETAIL.contourColor.map(v=>v/255));
    gl.uniform1f(u.browOpacity,DETAIL.browAlpha);
    gl.uniform1f(u.highlightOpacity,DETAIL.highlightAlpha);
    gl.uniform1f(u.contourOpacity,Math.min(.15,DETAIL.contourAlpha));
    gl.uniform2f(u.chinCoefficients,DETAIL.chinLift,DETAIL.chinNarrow);
    gl.uniform3f(u.midCoefficients,DETAIL.midFoldWidth,DETAIL.midSmooth,DETAIL.midLift);
    gl.clearColor(0,0,0,0);
    let vw=0, vh=0, lastPlacement, lastFace;
    return { close() {
      gl.deleteTexture(videoTex); gl.deleteTexture(maskTex); gl.deleteFramebuffer(fbo);
      gl.deleteProgram(mask.linked); gl.deleteProgram(render.linked);
      canvas.width=canvas.height=1;
    }, draw(video,rect,face,look) {
      if (![rect.left,rect.top,rect.width,rect.height,rect.x,rect.y,rect.ow,rect.oh].every(Number.isFinite) ||
          Math.min(rect.width,rect.height,rect.ow,rect.oh,video.videoWidth,video.videoHeight)<=0) {
        gl.clear(gl.COLOR_BUFFER_BIT);
        return;
      }
      const scale=Math.min(1,1280/Math.max(rect.width,rect.height));
      const width=Math.max(1,Math.round(rect.width*scale)), height=Math.max(1,Math.round(rect.height*scale));
      if (canvas.width!==width) canvas.width=width;
      if (canvas.height!==height) canvas.height=height;
      const placement=[rect.left,rect.top,rect.width,rect.height].join('/');
      if (lastPlacement!==placement) {
        Object.assign(canvas.style,{left:rect.left+'px',top:rect.top+'px',width:rect.width+'px',height:rect.height+'px'});
        lastPlacement=placement;
      }
      const geometry=face.mask;
      if (geometry!==lastFace) {
        gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);
        bind(1,null);
        gl.viewport(0,0,maskEdge,maskEdge);
        gl.useProgram(mask.linked);
        gl.uniform2fv(m['points[0]'],geometry.coordinates);
        gl.uniform4fv(m['shapeBounds[0]'],geometry.bounds);
        gl.uniform2fv(m.eyeAxis,geometry.axis);
        gl.uniform4fv(m.roi,geometry.roi);
        gl.uniform4fv(m.cheeks,geometry.cheeks);
        gl.uniform1f(m.span,geometry.span);
        gl.uniform1f(m.pad,geometry.motionPad);
        gl.drawArrays(gl.TRIANGLES,0,3);
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
        lastFace=geometry;
      }
      gl.viewport(0,0,width,height);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(render.linked);
      bind(0,videoTex);
      if (vw!==video.videoWidth || vh!==video.videoHeight) {
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,video);
        vw=video.videoWidth; vh=video.videoHeight;
      } else gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,gl.RGBA,gl.UNSIGNED_BYTE,video);
      bind(1,maskTex);
      gl.uniform4f(u.crop,-rect.x/rect.ow,-rect.y/rect.oh,rect.width/rect.ow,rect.height/rect.oh);
      gl.uniform2f(u.pix,1/vw,1/vh);
      gl.uniform4fv(u.roi,geometry.roi);
      gl.uniform2fv(u.faceShift,face.shift);
      gl.uniform2fv(u.faceAxis,geometry.axis);
      gl.uniform1f(u.faceSpan,geometry.span);
      const skin=look.bright || look.smooth || look.mid ? RETOUCH.skinAlpha*face.fade : 0;
      gl.uniform3f(u.mixLevel,skin,look.blush/100*RETOUCH.blushAlpha*face.fade,
        Math.min(RETOUCH.lipCap,look.lipstick/100*RETOUCH.lipAlpha)*face.lipTrust);
      gl.uniform2f(u.skinLevels,look.bright/100,look.smooth/100);
      gl.uniform1f(u.slim,Math.min(LIMITS.slim,look.slim)/100*face.shapeTrust);
      gl.uniform1f(u.chinLevel,Math.min(LIMITS.chin,look.chin || 0)/100*(face.chinTrust ?? 0));
      gl.uniform1f(u.midLevel,(look.mid || 0)/100*(face.midTrust ?? 0));
      gl.uniform4fv(u['handles[0]'],geometry.handles);
      gl.uniform4fv(u['chinHandles[0]'],geometry.chinHandles);
      gl.uniform4fv(u['folds[0]'],geometry.folds);
      gl.uniform4fv(u['lights[0]'],geometry.lights);
      gl.uniform4fv(u.lipLine,geometry.mouth);
      gl.uniform2fv(u['eyeLines[0]'],geometry.eyeLines);
      gl.uniform4fv(u['eyeHandles[0]'],geometry.eyeHandles);
      gl.uniform4fv(u['eyeBoxes[0]'],geometry.eyeBoxes);
      gl.uniform4fv(u['detailPoints[0]'],geometry.details);
      gl.uniform1f(u.eyeLevel,look.eye/100*(face.eyeTrust ?? 0));
      gl.uniform1f(u.eyeZoom,Math.min(LIMITS.eyes,look.eyes)/100*DETAIL.eyeWarp*(face.eyeTrust ?? 0));
      {
        const aspect=vh/vw, [mx,my,w,h]=geometry.roi;
        const x=mx+face.shift[0], y=my+face.shift[1];
        const margin=geometry.span*.21;
        const scaleX=width/rect.width, scaleY=height/rect.height;
        const l=Math.max(0,Math.floor((rect.x+(x-margin)*rect.ow)*scaleX));
        const r=Math.min(width,Math.ceil((rect.x+(x+w+margin)*rect.ow)*scaleX));
        const top=Math.max(0,Math.floor((rect.y+(y-margin)/aspect*rect.oh)*scaleY));
        const bottom=Math.min(height,Math.ceil((rect.y+(y+h+margin)/aspect*rect.oh)*scaleY));
        if (![l,r,top,bottom].every(Number.isFinite) || r<=l || bottom<=top) return;
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(l,height-bottom,r-l,bottom-top);
      }
      gl.drawArrays(gl.TRIANGLES,0,3);
      gl.disable(gl.SCISSOR_TEST);
    } };
  }

  function drawOverlay() {
    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    const s = session;
    if (makeup.mode !== 'grid' || !s?.faces.length || fullInfo.limitation) return;
    const rect = videoGeometry(s.video);
    if (!rect) {
      setMakeupVisibility(false);
      fullInfo.overlayGeometry = 'unsupported-or-invisible-video';
      if (fullInfo.active) report.lastFullscreen = { ...fullInfo };
      return;
    }
    fullInfo.overlayGeometry = 'mapped';
    if (fullInfo.active) report.lastFullscreen = { ...fullInfo };
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (overlay.width !== w) overlay.width = w;
    if (overlay.height !== h) overlay.height = h;
    Object.assign(overlay.style, {
      left: rect.left + 'px', top: rect.top + 'px',
      width: rect.width + 'px', height: rect.height + 'px'
    });
    const ctx = overlayCtx, connections = s.connections;
    const xScale = w / rect.width, yScale = h / rect.height;
    ctx.save();
    ctx.translate(rect.x * xScale, rect.y * yScale);
    const dw = rect.ow * xScale, dh = rect.oh * yScale;
    const contours = [
      ['rgba(80,245,210,0.48)', connections.tessellation],
      ['rgba(255,220,110,0.95)', connections.oval],
      ['rgba(255,115,175,0.95)', connections.lips],
      ['rgba(100,190,255,0.95)', connections.leftEye],
      ['rgba(100,190,255,0.95)', connections.rightEye],
      ['rgba(100,190,255,0.95)', connections.leftBrow],
      ['rgba(100,190,255,0.95)', connections.rightBrow]
    ];
    for (const points of s.faces) {
      for (const [color, pairs] of contours) {
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(1, dpr * 0.8);
        ctx.beginPath();
        for (const [a, b] of pairs) {
          if (!points[a] || !points[b]) continue;
          ctx.moveTo(points[a][0] * dw, points[a][1] * dh);
          ctx.lineTo(points[b][0] * dw, points[b][1] * dh);
        }
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  function redrawSoon() {
    if (geometryFrame) return;
    geometryFrame = requestAnimationFrame(() => { geometryFrame = 0; drawOverlay(); });
  }

  const videoObserver = typeof ResizeObserver === 'function' ? new ResizeObserver(redrawSoon) : null;
  function observeVideo() {
    videoObserver?.disconnect();
    if (selectedVideo) videoObserver?.observe(selectedVideo);
  }



  function mount() {
    if (host || document.getElementById(HOST_ID)) return;
    host = document.createElement('div');
    host.id = HOST_ID;
    host.style.cssText = 'all:initial!important;position:fixed!important;inset:0!important;width:100%!important;height:100%!important;z-index:2147483647!important;pointer-events:none!important;';
    document.documentElement.append(host);
    shadow = host.attachShadow({ mode: 'open' });
    shadow.innerHTML = `
      <style>
        :host{all:initial}
        #panel{position:fixed;top:48px;right:8px;width:min(350px,92vw);max-height:calc(100vh - 56px);overflow:auto;z-index:2147483647;box-sizing:border-box;background:#141a28;color:#eef2ff;border:1px solid #66718a;border-radius:12px;padding:12px;font:13px/1.45 system-ui,sans-serif;box-shadow:0 5px 20px #0009;pointer-events:auto}
        #toggle{position:fixed;top:8px;right:8px;z-index:2147483647;background:#24314a;color:#fff;border:1px solid #7a8aa8;border-radius:8px;padding:8px 11px;font:13px system-ui,sans-serif;pointer-events:auto}
        #panel[hidden]{display:none}
        button,select,textarea{box-sizing:border-box;font:inherit;color:#eef2ff;background:#27334b;border:1px solid #66718a;border-radius:7px;padding:7px}
        button{touch-action:manipulation}
        button:disabled{opacity:.45}
        .row{display:flex;gap:6px;flex-wrap:wrap;margin:7px 0}
        .row button{flex:1}
        #previewModes button[aria-pressed="true"]{background:#482c48;border-color:#d797ba}
        .strength{display:grid;grid-template-columns:3em 1fr 3em;align-items:center;gap:7px;margin:5px 0}
        .strength input{width:100%;accent-color:#ea98c3}
        .strength output{text-align:right;font-variant-numeric:tabular-nums}
        #retouchControls[hidden]{display:none}
        @media (pointer:coarse){
          #previewModes{gap:8px}
          #previewModes button,.strength input{min-height:44px}
        }
        select,textarea{width:100%;margin-top:5px}
        textarea{height:150px;font:10px/1.35 monospace;resize:vertical}
        summary{cursor:pointer;color:#c2cce1;margin-top:7px}
        #status{padding:7px;background:#202a3d;border-radius:7px;min-height:34px;margin:8px 0}
        .metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin:8px 0}
        .metric{background:#202a3d;border-radius:7px;padding:7px;text-align:center}
        .metric b{display:block;font-size:17px;color:#8ee8d4}
        .metric small{color:#b7c3d7;font-size:10px}
        .hint{font-size:11px;color:#bac5d7;margin-top:8px}
        #mesh{position:absolute;left:0;top:0;width:1px;height:1px;z-index:2147483646;pointer-events:none}
        #portrait{position:absolute;left:0;top:0;width:1px;height:1px;z-index:2147483645;pointer-events:none}
      </style>
      <canvas id="portrait" hidden></canvas><canvas id="mesh"></canvas>
      <button id="toggle">视频美妆 V0.4.8</button>
      <section id="panel" hidden>
        <strong>网页视频美妆 V0.4.8</strong>
        <div id="status" role="status">等待视频…</div>
        <select id="videoSelect" aria-label="选择视频"></select>
        <div class="row">
          <button id="scan">重扫视频</button>
          <button id="start">启动处理</button>
          <button id="stop" disabled>停止</button>
        </div>
        <div class="row"><button id="fullscreen">网页全屏</button></div>
        <div id="fullscreenNote" class="hint" aria-live="polite"></div>
        <div id="previewModes" class="row" role="group" aria-label="预览模式">
          <button data-preview="original" aria-pressed="true">原画</button>
          <button data-preview="beauty" aria-pressed="false">美颜</button>
          <button data-preview="grid" aria-pressed="false">网格</button>
        </div>
        <div id="retouchControls" hidden>
          ${Object.entries(CONTROL_LABELS).map(([id,label])=>`<label class="strength">${label} <input id="${id}" type="range" min="0" max="${LIMITS[id] ?? 100}" value="${makeup[id]}"><output id="${id}Value">${makeup[id]}%</output></label>`).join('')}
        </div>
        <div class="metrics">
          <div class="metric"><b id="faces">0</b><small>人脸数</small></div>
          <div class="metric"><b id="fps">0.0</b><small>推理 FPS</small></div>
          <div class="metric"><b id="render">—</b><small>视频 FPS</small></div>
          <div class="metric"><b id="latency">—</b><small>单次推理</small></div>
        </div>
        <div class="hint">执行设备：<span id="delegate">待初始化</span>。首次需要联网下载 MediaPipe WASM 与模型；视频帧只在本机处理，不上传。检测期间请保持网页前台。</div>
        <div class="row">
          <button id="copy">复制摘要</button>
          <button id="save">保存 JSON</button>
        </div>
        <details id="diagnostics">
          <summary>诊断数据</summary>
          <textarea id="output" readonly aria-label="诊断报告"></textarea>
        </details>
        <div class="hint">原画隐藏覆盖层。暂停、跳转或丢脸时，网格和美妆都会清除。</div>
      </section>
    `;
    overlay = shadow.getElementById('mesh');
    overlayCtx = overlay.getContext('2d');
    const controls = ['panel', 'toggle', 'status', 'videoSelect', 'scan', 'start', 'stop', 'fullscreen', 'fullscreenNote',
      'faces', 'fps', 'render', 'latency', 'delegate', 'output', 'copy', 'save', 'previewModes', 'diagnostics',
      'retouchControls', 'portrait', ...controlsForRetouch.flatMap(id=>[id,id+'Value'])];
    ui = Object.fromEntries(controls.map(id => [id, shadow.getElementById(id)]));
    report = newReport();
    ui.portrait.addEventListener('webglcontextlost', event => {
      event.preventDefault();
      portraitContextLost = true;
      portraitRenderer = null;
      hidePortrait();
      if (session && tracksMakeup()) status('等待图形设备恢复。');
    });
    ui.portrait.addEventListener('webglcontextrestored', () => {
      portraitContextLost = false;
      if (session) session.renderFailed = false;
    });
    ui.previewModes.addEventListener('click', event => {
      const selected = event.target.closest('button[data-preview]');
      if (!selected) return;
      makeup.mode = selected.dataset.preview;
      if (!tracksFace()) pendingStart = null;
      hidePortrait();
      if (tracksFace() && session && !session.engine) void openEngine(session);
      report.makeup.mode = makeup.mode;
      for (const button of ui.previewModes.querySelectorAll('button')) {
        button.setAttribute('aria-pressed', String(button === selected));
      }
      ui.retouchControls.hidden = !tracksMakeup();
      if (tracksFace() && !session) startTracking();
      if (session) playbackStatus(session);
      statistics(session);
      drawOverlay();
    });
    function setIntensity(effect, value) {
      makeup[effect] = Number(value);
      report.makeup[effect] = makeup[effect];
      ui[effect].value = makeup[effect];
      ui[effect + 'Value'].value = makeup[effect] + '%';
    }
    for (const effect of controlsForRetouch) {
      ui[effect].addEventListener('input', () => {
        setIntensity(effect, ui[effect].value);
        drawOverlay();
      });
    }
    ui.toggle.addEventListener('click', () => {
      ui.panel.hidden = !ui.panel.hidden;
      if (!ui.panel.hidden) { scanVideos(); showReport(); }
    });
    ui.scan.addEventListener('click', () => { scanVideos(); showReport(); });
    ui.videoSelect.addEventListener('change', () => {
      const video = videos[Number(ui.videoSelect.value)] || null;
      if (video === selectedVideo) return;
      pendingStart = null;
      if (session) stopTracking('视频已切换。');
      selectedVideo = video;
      observeVideo();
      syncFullscreen();
      status('视频已切换，确认后启动。');
      showReport();
    });
    ui.start.addEventListener('click', startTracking);
    ui.stop.addEventListener('click', () => stopTracking());
    for (const event of ['playing','loadeddata','seeked']) {
      document.addEventListener(event, current => {
        if (pendingStart && pendingStart === selectedVideo && current.composedPath()[0] === pendingStart) startTracking();
      }, true);
    }
    ui.fullscreen.addEventListener('click', togglePlayerFullscreen);
    ui.diagnostics.addEventListener('toggle', () => { if (ui.diagnostics.open) showReport(); });
    ui.copy.addEventListener('click', async () => {
      showReport();
      try { await navigator.clipboard.writeText(ui.output.value); }
      catch (_) { ui.diagnostics.open = true; ui.output.focus(); ui.output.select(); }
    });
    ui.save.addEventListener('click', () => {
      showReport(true);
      const url = URL.createObjectURL(new Blob([ui.output.value], { type: 'application/json' }));
      showReport();
      const link = document.createElement('a');
      link.href = url;
      link.download = 'video-face-tracking-v0.4.8-report.json';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    });
    document.addEventListener('encrypted', event => {
      const video = event.composedPath()[0];
      if (!(video instanceof HTMLVideoElement)) return;
      protectedVideos.add(video);
      if (session?.video === video) {
        record('errors', { operation: 'media-event', stage: 'pixel-access', message: '收到 EME encrypted 事件' });
        stopTracking('检测到 DRM 保护，已停止取帧。');
      }
    }, true);
    document.addEventListener('fullscreenchange', syncFullscreen);
    document.addEventListener('webkitfullscreenchange', syncFullscreen);
    window.addEventListener('resize', redrawSoon);
    window.addEventListener('scroll', redrawSoon, true);
    window.addEventListener('pagehide', () => {
      stopTracking('离开页面，已停止跟踪。');
      videoObserver?.disconnect();
      cancelAnimationFrame(geometryFrame);
      geometryFrame = 0;
    });
    window.addEventListener('pageshow', () => { observeVideo(); syncFullscreen(); });
    scanVideos();
    showReport();
  }

  if (document.documentElement && !document.getElementById(HOST_ID)) mount();
})();


