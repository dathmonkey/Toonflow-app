// Toonflow media provider for a local ComfyUI server (no API key).
// Import in Toonflow: Settings → Media models → Add provider → Custom provider → File import.
// Images: SDXL checkpoints. Video: Wan 2.2 I2V 14B (fp8) + LightX2V 4-step LoRAs.
// Talking video: Wan 2.1 I2V 14B (fp8) + InfiniteTalk (native ComfyUI nodes). Voice: IndexTTS2 through
// localProviders/indexTtsServer.py. The model file names below must exist in your ComfyUI models folders.

type MediaInput =
  | { type: "url"; url: string; mimeType?: string; name?: string }
  | { type: "base64"; data: string; mimeType: string; name?: string }
  | { type: "binary"; data: Uint8Array; mimeType: string; name?: string };
type MediaAsset = { mediaType: "image" | "video" | "audio"; type: "binary"; data: Uint8Array; mimeType: string };
type AudioRequest = {
  model: string; text?: string; prompt?: string; audios?: (MediaInput & { text?: string })[]; voice?: string;
  emotion?: string; other?: Record<string, unknown>;
};
type ImageRequest = {
  model: string; prompt: string; images?: MediaInput[]; mask?: MediaInput; n?: number;
  ratio?: string; size?: string; quality?: string; outputFormat?: string; other?: Record<string, unknown>;
};
type VideoRequest = {
  model: string; prompt: string; mode?: unknown; images?: MediaInput[]; videos?: MediaInput[]; audios?: MediaInput[];
  firstFrame?: MediaInput; lastFrame?: MediaInput; duration?: number; ratio?: string; resolution?: string;
  generateAudio?: boolean; watermark?: boolean; other?: Record<string, unknown>;
};
type Context = {
  config: { comfyUrl?: string; ttsUrl?: string };
  signal?: AbortSignal;
  tool: { fetch: typeof fetch };
};
type Workflow = Record<string, { class_type: string; inputs: Record<string, unknown> }>;

export default {
  id: "localComfyUI",
  label: "ComfyUI (local)",
  version: "2.4.0",
  readme: "Runs image, video, voice and lip-sync generation on your own computer. Images use SDXL checkpoints (text-to-image, or image-to-image restyle from one reference). Video uses Wan 2.2 image-to-video 14B with the LightX2V 4-step LoRAs; add an optional end frame to chain shots smoothly. Talking video uses InfiniteTalk: give it one image and one speech clip (up to 60 seconds) and it animates the face to the speech, at 480p or 720p (720p takes several times longer); the video runs as long as the speech, and each extra 3 seconds adds another generation pass. Voice uses IndexTTS2: pick a sample voice or connect a 5-20 second audio clip to clone, and optionally describe the emotion. Keep ComfyUI and the IndexTTS2 voice service (localProviders/indexTtsServer.py) running while you generate.",
  rules: [{
    type: "input", field: "comfyUrl", title: "ComfyUI address", value: "http://127.0.0.1:8188",
    validate: [{ required: true, message: "Enter the ComfyUI address" }],
  }, {
    type: "input", field: "ttsUrl", title: "IndexTTS2 voice service address", value: "http://127.0.0.1:7861",
    validate: [{ required: true, message: "Enter the voice service address" }],
  }],
  models: [
    { id: "sdxl-realvis5", label: "RealVisXL V5 (photoreal, SDXL)", type: "image", mode: ["text", "singleImage"], imageSizes: ["1K"], imageRatios: ["9:16", "16:9", "1:1", "3:4", "4:3"], rules: [{ type: "slider", field: "strength", title: "Restyle strength (with a reference image: higher changes it more)", value: 0.55, props: { min: 0.1, max: 1, step: 0.05 } }] },
    { id: "sdxl-juggernaut11", label: "Juggernaut XI (cinematic, SDXL)", type: "image", mode: ["text", "singleImage"], imageSizes: ["1K"], imageRatios: ["9:16", "16:9", "1:1", "3:4", "4:3"], rules: [{ type: "slider", field: "strength", title: "Restyle strength (with a reference image: higher changes it more)", value: 0.55, props: { min: 0.1, max: 1, step: 0.05 } }] },
    { id: "sdxl-arthemy-comics", label: "Arthemy Comics (illustrated, Illustrious)", type: "image", mode: ["text", "singleImage"], imageSizes: ["1K"], imageRatios: ["9:16", "16:9", "1:1", "3:4", "4:3"], rules: [{ type: "slider", field: "strength", title: "Restyle strength (with a reference image: higher changes it more)", value: 0.55, props: { min: 0.1, max: 1, step: 0.05 } }] },
    {
      id: "wan22-i2v-fast", label: "Wan 2.2 image-to-video (4-step)", type: "video", audio: false,
      mode: ["singleImage", "endFrameOptional"],
      durationResolutionMap: [{ duration: [3, 5], resolution: ["480p", "720p"], ratio: ["9:16", "16:9", "1:1"] }],
    },
    {
      // The id keeps its original name so canvases that already use it keep working; 720p is a resolution choice.
      id: "infinitetalk-480p", label: "InfiniteTalk lip-sync (Wan 2.1, image + speech)", type: "video", audio: false,
      mode: [["imageReference:1", "audioReference:1"]],
      durationResolutionMap: [{ duration: [3, 5, 10, 15, 20, 30, 60], resolution: ["480p", "720p"], ratio: ["9:16", "16:9", "1:1"] }],
    },
    {
      id: "indextts2", label: "IndexTTS2 voice (clone + emotion)", type: "audio",
      voices: [
        { title: "Sample voice 01", voice: "voice_01" }, { title: "Sample voice 02", voice: "voice_02" },
        { title: "Sample voice 05", voice: "voice_05" }, { title: "Sample voice 06", voice: "voice_06" },
        { title: "Sample voice 07", voice: "voice_07" }, { title: "Sample voice 09", voice: "voice_09" },
        { title: "Sample voice 11", voice: "voice_11" }, { title: "Sample voice 12", voice: "voice_12" },
      ],
      rules: [
        { type: "input", field: "emotion", title: "Emotion (describe it, e.g. scared whisper)", value: "" },
        { type: "inputNumber", field: "emotionStrength", title: "Emotion strength (0-1)", value: 0.6, props: { min: 0, max: 1, step: 0.1 } },
      ],
    },
  ],

  async generateImage(this: Context, request: ImageRequest): Promise<MediaAsset[]> {
    const checkpoints: Record<string, { ckpt: string; steps: number; cfg: number; sampler: string; scheduler: string }> = {
      "sdxl-realvis5": { ckpt: "RealVisXL_V5.0_fp16.safetensors", steps: 30, cfg: 5, sampler: "dpmpp_2m_sde", scheduler: "karras" },
      "sdxl-juggernaut11": { ckpt: "Juggernaut-XI-byRunDiffusion.safetensors", steps: 30, cfg: 4.5, sampler: "dpmpp_2m_sde", scheduler: "karras" },
      "sdxl-arthemy-comics": { ckpt: "ArthemyComics-Illustrious_v80.safetensors", steps: 28, cfg: 5.5, sampler: "euler_ancestral", scheduler: "normal" },
    };
    const sizes: Record<string, [number, number]> = {
      "9:16": [768, 1344], "16:9": [1344, 768], "1:1": [1024, 1024], "3:4": [896, 1152], "4:3": [1152, 896],
    };
    const preset = checkpoints[request.model];
    if (!preset) throw new Error("Unknown ComfyUI image model: " + request.model);
    if (!request.prompt?.trim()) throw new Error("Enter a prompt");
    const ratio = request.ratio ?? "9:16";
    const size = sizes[ratio];
    if (!size) throw new Error("Unsupported aspect ratio: " + ratio);
    if (request.mask) throw new Error("Masks are not supported by this workflow");
    if ((request.images?.length ?? 0) > 1) throw new Error("Image-to-image takes one reference image");
    const count = request.n ?? 1;
    if (!Number.isInteger(count) || count < 1 || count > 4) throw new Error("Generate between 1 and 4 images");

    const base = comfyBase(this.config.comfyUrl);
    const signal = withTimeout(this.signal, 15 * 60_000);
    const negative = "lowres, blurry, deformed, bad anatomy, extra fingers, watermark, text, logo, jpeg artifacts";
    const workflow: Workflow = {
      "1": { class_type: "CheckpointLoaderSimple", inputs: { ckpt_name: preset.ckpt } },
      "2": { class_type: "CLIPTextEncode", inputs: { text: request.prompt, clip: ["1", 1] } },
      "3": { class_type: "CLIPTextEncode", inputs: { text: negative, clip: ["1", 1] } },
      "4": { class_type: "EmptyLatentImage", inputs: { width: size[0], height: size[1], batch_size: count } },
      "5": {
        class_type: "KSampler",
        inputs: {
          model: ["1", 0], positive: ["2", 0], negative: ["3", 0], latent_image: ["4", 0], seed: randomSeed(),
          steps: preset.steps, cfg: preset.cfg, sampler_name: preset.sampler, scheduler: preset.scheduler, denoise: 1,
        },
      },
      "6": { class_type: "VAEDecode", inputs: { samples: ["5", 0], vae: ["1", 2] } },
      "7": { class_type: "SaveImage", inputs: { images: ["6", 0], filename_prefix: "toonflow/image" } },
    };
    const reference = request.images?.[0];
    if (reference) {
      // Image-to-image: keep the reference's composition and identity cues, restyle per the prompt.
      const name = await uploadFile.call(this, base, reference, signal);
      const strength = Number(request.other?.strength ?? 0.55);
      if (!(strength > 0 && strength <= 1)) throw new Error("Strength must be between 0 and 1");
      workflow["8"] = { class_type: "LoadImage", inputs: { image: name } };
      workflow["9"] = { class_type: "ImageScale", inputs: { image: ["8", 0], upscale_method: "lanczos", width: size[0], height: size[1], crop: "center" } };
      workflow["10"] = { class_type: "VAEEncode", inputs: { pixels: ["9", 0], vae: ["1", 2] } };
      workflow["11"] = { class_type: "RepeatLatentBatch", inputs: { samples: ["10", 0], amount: count } };
      workflow["5"].inputs.latent_image = ["11", 0];
      workflow["5"].inputs.denoise = strength;
    }
    const files = await runWorkflow.call(this, base, workflow, "7", signal);
    return Promise.all(files.map(file => download.call(this, base, file, "image", signal)));
  },

  async generateVideo(this: Context, request: VideoRequest): Promise<MediaAsset[]> {
    if (request.model === "infinitetalk-480p") return talkingVideo.call(this, request);
    if (request.model !== "wan22-i2v-fast") throw new Error("Unknown ComfyUI video model: " + request.model);
    if (!request.prompt?.trim()) throw new Error("Enter a prompt");
    if (request.videos?.length || request.audios?.length) throw new Error("Reference videos and audio are not supported by this workflow");
    if (request.generateAudio) throw new Error("This workflow does not generate audio");
    const start = request.firstFrame ?? request.images?.[0];
    if (!start) throw new Error("Connect a start image");
    if ((request.images?.length ?? 0) > 1) throw new Error("Use one start image (and optionally an end frame)");
    const duration = request.duration ?? 5;
    if (duration !== 3 && duration !== 5) throw new Error("Duration must be 3 or 5 seconds");
    const dims: Record<string, Record<string, [number, number]>> = {
      "480p": { "9:16": [480, 832], "16:9": [832, 480], "1:1": [640, 640] },
      "720p": { "9:16": [720, 1280], "16:9": [1280, 720], "1:1": [960, 960] },
    };
    const size = dims[request.resolution ?? "480p"]?.[request.ratio ?? "9:16"];
    if (!size) throw new Error("Unsupported resolution or aspect ratio");

    const base = comfyBase(this.config.comfyUrl);
    const signal = withTimeout(this.signal, 45 * 60_000);
    const startName = await uploadFile.call(this, base, start, signal);
    const endName = request.lastFrame ? await uploadFile.call(this, base, request.lastFrame, signal) : undefined;
    const fps = 16;
    const negative = "static, frozen, blurry, low quality, jpeg artifacts, deformed, distorted face, extra limbs, flicker, subtitles, watermark, text";
    const seed = randomSeed();
    const workflow: Workflow = {
      "1": { class_type: "UNETLoader", inputs: { unet_name: "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", weight_dtype: "default" } },
      "2": { class_type: "UNETLoader", inputs: { unet_name: "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", weight_dtype: "default" } },
      "3": { class_type: "LoraLoaderModelOnly", inputs: { model: ["1", 0], lora_name: "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", strength_model: 1 } },
      "4": { class_type: "LoraLoaderModelOnly", inputs: { model: ["2", 0], lora_name: "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", strength_model: 1 } },
      "5": { class_type: "ModelSamplingSD3", inputs: { model: ["3", 0], shift: 5 } },
      "6": { class_type: "ModelSamplingSD3", inputs: { model: ["4", 0], shift: 5 } },
      "7": { class_type: "CLIPLoader", inputs: { clip_name: "umt5_xxl_fp8_e4m3fn_scaled.safetensors", type: "wan" } },
      "8": { class_type: "CLIPTextEncode", inputs: { text: request.prompt, clip: ["7", 0] } },
      "9": { class_type: "CLIPTextEncode", inputs: { text: negative, clip: ["7", 0] } },
      "10": { class_type: "VAELoader", inputs: { vae_name: "wan_2.1_vae.safetensors" } },
      "11": { class_type: "LoadImage", inputs: { image: startName } },
      "12": endName
        ? { class_type: "WanFirstLastFrameToVideo", inputs: { positive: ["8", 0], negative: ["9", 0], vae: ["10", 0], width: size[0], height: size[1], length: duration * fps + 1, batch_size: 1, start_image: ["11", 0], end_image: ["17", 0] } }
        : { class_type: "WanImageToVideo", inputs: { positive: ["8", 0], negative: ["9", 0], vae: ["10", 0], width: size[0], height: size[1], length: duration * fps + 1, batch_size: 1, start_image: ["11", 0] } },
      "13": {
        class_type: "KSamplerAdvanced",
        inputs: {
          model: ["5", 0], add_noise: "enable", noise_seed: seed, steps: 4, cfg: 1, sampler_name: "euler", scheduler: "simple",
          positive: ["12", 0], negative: ["12", 1], latent_image: ["12", 2], start_at_step: 0, end_at_step: 2, return_with_leftover_noise: "enable",
        },
      },
      "14": {
        class_type: "KSamplerAdvanced",
        inputs: {
          model: ["6", 0], add_noise: "disable", noise_seed: seed, steps: 4, cfg: 1, sampler_name: "euler", scheduler: "simple",
          positive: ["12", 0], negative: ["12", 1], latent_image: ["13", 0], start_at_step: 2, end_at_step: 10000, return_with_leftover_noise: "disable",
        },
      },
      "15": { class_type: "VAEDecode", inputs: { samples: ["14", 0], vae: ["10", 0] } },
      "16": { class_type: "CreateVideo", inputs: { images: ["15", 0], fps } },
      "18": { class_type: "SaveVideo", inputs: { video: ["16", 0], filename_prefix: "toonflow/video", format: "mp4", codec: "h264" } },
    };
    if (endName) workflow["17"] = { class_type: "LoadImage", inputs: { image: endName } };
    const files = await runWorkflow.call(this, base, workflow, "18", signal);
    const video = files.find(file => /\.(mp4|webm|mov|mkv)$/i.test(file.filename));
    if (!video) throw new Error("ComfyUI finished but returned no video file");
    return [await download.call(this, base, video, "video", signal)];
  },

  async generateAudio(this: Context, request: AudioRequest): Promise<MediaAsset[]> {
    if (request.model !== "indextts2") throw new Error("Unknown voice model: " + request.model);
    const text = (request.text ?? request.prompt ?? "").trim();
    if (!text) throw new Error("Enter the line to speak");
    if ((request.audios?.length ?? 0) > 1) throw new Error("Connect at most one voice sample to clone");
    const strength = Number(request.other?.emotionStrength ?? 0.6);
    if (!(strength >= 0 && strength <= 1)) throw new Error("Emotion strength must be between 0 and 1");
    const signal = withTimeout(this.signal, 10 * 60_000);
    const sample = request.audios?.[0] ? await mediaBytes.call(this, request.audios[0], signal) : undefined;
    const base = serviceBase(this.config.ttsUrl, "http://127.0.0.1:7861", "voice service");
    const response = await this.tool.fetch(base + "/tts", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal,
      body: JSON.stringify({
        text, voice: request.voice || "voice_02", emotion: String(request.other?.emotion ?? request.emotion ?? ""), emotionStrength: strength,
        ...(sample ? { reference: Buffer.from(sample.data).toString("base64"), referenceType: sample.mimeType } : {}),
      }),
    }).catch((error: unknown) => {
      if (signal.aborted) throw error;
      throw new Error("Cannot reach the IndexTTS2 voice service at " + base + ". Start localProviders/indexTtsServer.py first.");
    });
    if (!response.ok) {
      const failure = await response.json().catch(() => ({})) as { error?: string };
      throw new Error(failure.error ?? "The voice service failed (HTTP " + response.status + ")");
    }
    return [{ mediaType: "audio", type: "binary", data: new Uint8Array(await response.arrayBuffer()), mimeType: "audio/wav" }];
  },
};

async function talkingVideo(this: Context, request: VideoRequest): Promise<MediaAsset[]> {
  const image = request.firstFrame ?? request.images?.[0];
  const speech = request.audios?.[0];
  if (!image || !speech) throw new Error("Connect one image of the speaker and one speech clip");
  if ((request.images?.length ?? 0) > 1 || (request.audios?.length ?? 0) > 1 || request.videos?.length) throw new Error("Use exactly one image and one speech clip");
  const dims: Record<string, Record<string, [number, number]>> = {
    "480p": { "9:16": [480, 832], "16:9": [832, 480], "1:1": [640, 640] },
    "720p": { "9:16": [720, 1280], "16:9": [1280, 720], "1:1": [960, 960] },
  };
  const resolution = request.resolution ?? "480p";
  const size = dims[resolution]?.[request.ratio ?? "9:16"];
  if (!size) throw new Error("Unsupported resolution or aspect ratio");

  const base = comfyBase(this.config.comfyUrl);
  const speechBytes = await mediaBytes.call(this, speech, withTimeout(this.signal, 5 * 60_000));
  // Non-WAV speech has no cheap length reading, so it falls back to the duration picked in the node.
  const seconds = wavSeconds(speechBytes.data) ?? request.duration ?? 3.2;
  // ACT: long lines run as one ComfyUI job of chained passes; 60 s (about 21 passes) bounds the time and the
  // frames held in memory. Longer scenes should be split into lines.
  if (seconds > 60) throw new Error("Speech clips can be at most 60 seconds; split longer dialogue into separate lines");
  // InfiniteTalk renders 25 fps in passes of up to 81 frames (4n+1). Each later pass re-reads the last 9 frames as
  // motion context, continues the audio from there, and adds 72 new frames.
  const blockLength = (frames: number) => Math.max(5, Math.min(81, Math.ceil((frames - 1) / 4) * 4 + 1));
  const totalFrames = Math.max(5, Math.round(seconds * 25));
  const passes = [blockLength(totalFrames)];
  for (let made = passes[0]; made < totalFrames; made += passes[passes.length - 1] - 9) passes.push(blockLength(totalFrames - made + 9));
  const signal = withTimeout(this.signal, (10 + (resolution === "720p" ? 15 : 5) * passes.length) * 60_000);
  const imageName = await uploadFile.call(this, base, image, signal);
  const audioName = await uploadFile.call(this, base, { type: "binary", ...speechBytes }, signal);
  const workflow: Workflow = {
    "1": { class_type: "UNETLoader", inputs: { unet_name: `Wan2_1-I2V-14B-${resolution}_fp8_e4m3fn_scaled_KJ.safetensors`, weight_dtype: "default" } },
    // ACT: LightX2V only publishes a 480p step-distill LoRA; it is reused for the 720p base model.
    "2": { class_type: "LoraLoaderModelOnly", inputs: { model: ["1", 0], lora_name: "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", strength_model: 1 } },
    "3": { class_type: "CLIPLoader", inputs: { clip_name: "umt5_xxl_fp8_e4m3fn_scaled.safetensors", type: "wan" } },
    "4": { class_type: "VAELoader", inputs: { vae_name: "wan_2.1_vae.safetensors" } },
    "5": { class_type: "ModelPatchLoader", inputs: { name: "wan2.1_infiniteTalk_single_fp16.safetensors" } },
    "6": { class_type: "AudioEncoderLoader", inputs: { audio_encoder_name: "wav2vec2-chinese-base_fp16.safetensors" } },
    "7": { class_type: "LoadAudio", inputs: { audio: audioName } },
    "8": { class_type: "AudioEncoderEncode", inputs: { audio_encoder: ["6", 0], audio: ["7", 0] } },
    "9": { class_type: "LoadImage", inputs: { image: imageName } },
    "10": { class_type: "CLIPTextEncode", inputs: { clip: ["3", 0], text: request.prompt?.trim() || "A person is talking, natural head movement." } },
    "11": { class_type: "ConditioningZeroOut", inputs: { conditioning: ["10", 0] } },
    "12": { class_type: "KSamplerSelect", inputs: { sampler_name: "euler" } },
  };
  const seed = randomSeed();
  let frames: [string, number] | undefined;
  passes.forEach((length, index) => {
    const id = (offset: number) => String(100 + index * 10 + offset);
    workflow[id(0)] = {
      class_type: "WanInfiniteTalkToVideo",
      inputs: {
        mode: "single_speaker", model: ["2", 0], model_patch: ["5", 0], positive: ["10", 0], negative: ["11", 0], vae: ["4", 0],
        width: size[0], height: size[1], length, audio_encoder_output_1: ["8", 0], motion_frame_count: 9, audio_scale: 1,
        start_image: ["9", 0], ...(frames ? { previous_frames: frames } : {}),
      },
    };
    workflow[id(1)] = { class_type: "BasicScheduler", inputs: { model: [id(0), 0], scheduler: "normal", steps: 6, denoise: 1 } };
    workflow[id(2)] = { class_type: "CFGGuider", inputs: { model: [id(0), 0], positive: [id(0), 1], negative: [id(0), 2], cfg: 1 } };
    workflow[id(3)] = { class_type: "RandomNoise", inputs: { noise_seed: seed + index } };
    workflow[id(4)] = { class_type: "SamplerCustomAdvanced", inputs: { noise: [id(3), 0], guider: [id(2), 0], sampler: ["12", 0], sigmas: [id(1), 0], latent_image: [id(0), 3] } };
    workflow[id(5)] = { class_type: "VAEDecode", inputs: { samples: [id(4), 0], vae: ["4", 0] } };
    if (!frames) return void (frames = [id(5), 0]);
    // Drop the 9 overlapping context frames before appending this pass.
    workflow[id(6)] = { class_type: "ImageFromBatch", inputs: { image: [id(5), 0], batch_index: 9, length: 4096 } };
    workflow[id(7)] = { class_type: "ImageBatch", inputs: { image1: frames, image2: [id(6), 0] } };
    frames = [id(7), 0];
  });
  workflow["20"] = { class_type: "CreateVideo", inputs: { images: frames, audio: ["7", 0], fps: 25 } };
  workflow["21"] = { class_type: "SaveVideo", inputs: { video: ["20", 0], filename_prefix: "toonflow/talk", format: "mp4", codec: "h264" } };
  const files = await runWorkflow.call(this, base, workflow, "21", signal);
  const video = files.find(file => /\.(mp4|webm|mov|mkv)$/i.test(file.filename));
  if (!video) throw new Error("ComfyUI finished but returned no video file");
  return [await download.call(this, base, video, "video", signal)];
}

/** Length of a PCM WAV file in seconds, or undefined for other formats. */
function wavSeconds(data: Uint8Array) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const tag = (offset: number) => String.fromCharCode(...data.subarray(offset, offset + 4));
  if (data.length < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") return undefined;
  let byteRate = 0;
  for (let offset = 12; offset + 8 <= data.length; offset += 8 + view.getUint32(offset + 4, true) + (view.getUint32(offset + 4, true) % 2)) {
    if (tag(offset) === "fmt ") byteRate = view.getUint32(offset + 16, true);
    if (tag(offset) === "data") return byteRate ? Math.min(view.getUint32(offset + 4, true), data.length - offset - 8) / byteRate : undefined;
  }
  return undefined;
}

type OutputFile = { filename: string; subfolder?: string; type?: string };

function comfyBase(value?: string) {
  return serviceBase(value, "http://127.0.0.1:8188", "ComfyUI address");
}

function serviceBase(value: string | undefined, fallback: string, name: string) {
  const url = new URL((value ?? "").trim() || fallback);
  if (!["http:", "https:"].includes(url.protocol)) throw new Error("The " + name + " must start with http:// or https://");
  return url.href.replace(/\/+$/, "");
}

function withTimeout(signal: AbortSignal | undefined, ms: number) {
  return AbortSignal.any([AbortSignal.timeout(ms), ...(signal ? [signal] : [])]);
}

function randomSeed() {
  return Math.floor(Math.random() * 2 ** 48);
}

function sleep(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason);
    const onAbort = () => { clearTimeout(timer); reject(signal.reason); };
    const timer = setTimeout(() => { signal.removeEventListener("abort", onAbort); resolve(); }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

async function mediaBytes(this: Context, input: MediaInput, signal: AbortSignal): Promise<{ data: Uint8Array; mimeType: string }> {
  if (input.type === "binary") return { data: input.data, mimeType: input.mimeType };
  if (input.type === "base64") return { data: new Uint8Array(Buffer.from(input.data, "base64")), mimeType: input.mimeType };
  const response = await this.tool.fetch(input.url, { signal });
  if (!response.ok) throw new Error("Could not read the reference file (HTTP " + response.status + ")");
  return { data: new Uint8Array(await response.arrayBuffer()), mimeType: input.mimeType ?? response.headers.get("content-type") ?? "image/png" };
}

async function uploadFile(this: Context, base: string, input: MediaInput, signal: AbortSignal): Promise<string> {
  const { data, mimeType } = await mediaBytes.call(this, input, signal);
  const extension = ({ "image/jpeg": "jpg", "image/webp": "webp", "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/ogg": "ogg", "audio/flac": "flac" } as Record<string, string>)[mimeType.toLowerCase()]
    ?? (mimeType.startsWith("audio/") ? "wav" : "png");
  const filename = "toonflow_" + Date.now().toString(36) + "_" + randomSeed().toString(36) + "." + extension;
  const boundary = "----toonflow" + randomSeed().toString(36);
  const encoder = new TextEncoder();
  const field = (name: string, value: string) => encoder.encode("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + name + "\"\r\n\r\n" + value + "\r\n");
  const body = new Blob([
    field("type", "input"),
    field("overwrite", "false"),
    encoder.encode("--" + boundary + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"" + filename + "\"\r\nContent-Type: " + mimeType + "\r\n\r\n"),
    data,
    encoder.encode("\r\n--" + boundary + "--\r\n"),
  ]);
  const response = await this.tool.fetch(base + "/upload/image", {
    method: "POST", headers: { "Content-Type": "multipart/form-data; boundary=" + boundary }, body, signal,
  });
  if (!response.ok) throw new Error("ComfyUI rejected the file upload (HTTP " + response.status + ")");
  const result = await response.json() as { name?: string; subfolder?: string };
  if (!result?.name) throw new Error("ComfyUI did not return an uploaded file name");
  return result.subfolder ? result.subfolder + "/" + result.name : result.name;
}

async function runWorkflow(this: Context, base: string, workflow: Workflow, outputNode: string, signal: AbortSignal): Promise<OutputFile[]> {
  const submit = await this.tool.fetch(base + "/prompt", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt: workflow, client_id: "toonflow" }), signal,
  });
  const submitted = await submit.json().catch(() => ({})) as { prompt_id?: string; error?: { message?: string }; node_errors?: Record<string, { errors?: { message?: string; details?: string }[] }> };
  if (!submit.ok || !submitted.prompt_id) {
    const details = Object.values(submitted.node_errors ?? {}).flatMap(node => node.errors ?? []).map(error => [error.message, error.details].filter(Boolean).join(": "));
    throw new Error("ComfyUI rejected the workflow: " + ([submitted.error?.message, ...details].filter(Boolean).join("; ") || "HTTP " + submit.status));
  }
  const id = submitted.prompt_id;
  for (;;) {
    await sleep(2000, signal);
    const response = await this.tool.fetch(base + "/history/" + encodeURIComponent(id), { signal });
    if (!response.ok) continue;
    const history = await response.json() as Record<string, { status?: { status_str?: string; completed?: boolean; messages?: [string, { exception_message?: string }][] }; outputs?: Record<string, Record<string, unknown>> }>;
    const entry = history[id];
    if (!entry) continue;
    if (entry.status?.status_str === "error") {
      const failure = entry.status.messages?.find(([kind]) => kind === "execution_error")?.[1]?.exception_message;
      throw Object.assign(new Error("ComfyUI failed: " + (failure ?? "unknown error")), { code: "MEDIA_TASK_FAILED" });
    }
    if (!entry.status?.completed) continue;
    const output = entry.outputs?.[outputNode] ?? {};
    const files = Object.values(output).flatMap(value => Array.isArray(value) ? value : [])
      .filter((item): item is OutputFile => !!item && typeof item === "object" && typeof (item as OutputFile).filename === "string");
    if (!files.length) throw new Error("ComfyUI finished but returned no output files");
    return files;
  }
}

async function download(this: Context, base: string, file: OutputFile, mediaType: "image" | "video" | "audio", signal: AbortSignal): Promise<MediaAsset> {
  const query = new URLSearchParams({ filename: file.filename, subfolder: file.subfolder ?? "", type: file.type ?? "output" });
  const response = await this.tool.fetch(base + "/view?" + query, { signal });
  if (!response.ok) throw new Error("Could not download the ComfyUI result (HTTP " + response.status + ")");
  const extension = file.filename.split(".").pop()?.toLowerCase() ?? "";
  const mimeType = ({ png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", mp4: "video/mp4", webm: "video/webm", mov: "video/quicktime", mkv: "video/x-matroska", wav: "audio/wav", mp3: "audio/mpeg", flac: "audio/flac" } as Record<string, string>)[extension]
    ?? response.headers.get("content-type") ?? "application/octet-stream";
  return { mediaType, type: "binary", data: new Uint8Array(await response.arrayBuffer()), mimeType };
}
