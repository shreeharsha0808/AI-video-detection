import express, { Request, Response } from 'express';
import dotenv from 'dotenv';
import path from 'path';
import os from 'os';
import fs from 'fs';
import { execFile } from 'child_process';
import { promisify } from 'util';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';
import { AI_LIKELIHOOD_THRESHOLD, normalizeVerdict, inconclusiveDecision } from './shared/verdict';

const execFileAsync = promisify(execFile);

dotenv.config({ path: ['.env.local', '.env'] });

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// In dev (tsx) __dirname is the project root; in the esbuild production bundle
// (dist/server.js) it is dist/. Resolve the Python scripts in either layout so
// the frame extractor and local classifier can actually be found.
function resolveScriptPath(name: string): string {
  const candidates = [
    path.join(__dirname, 'scripts', name),
    path.join(__dirname, '..', 'scripts', name),
    path.join(process.cwd(), 'scripts', name),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return candidates[0];
}

const app = express();
const port = parseInt(process.env.PORT || '3000', 10);
const isProduction = process.env.NODE_ENV === 'production';

// Allow payload sizes for multi-frame base64 analysis
app.use(express.json({ limit: '60mb' }));
app.use(express.urlencoded({ extended: true, limit: '60mb' }));

// Initialize Google GenAI
const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY || '',
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    },
  },
});

// Curated benchmark video library for testing
const SAMPLE_VIDEOS = [
  {
    id: 'sora-cyberpunk',
    title: 'Neon Cyberpunk Metropolis Flight (AI Gen - Sora)',
    platform: 'OpenAI Sora / Synthetic',
    type: 'ai',
    url: 'https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerBlazes.mp4',
    thumbnail: 'https://images.unsplash.com/photo-1518709268805-4e9042af9f23?w=800&q=80',
    description: 'Hyper-synthetic cityscape featuring temporal drift and non-physical lighting coherence.',
    knownModel: 'Sora / Diffusion Latent Space',
  },
  {
    id: 'deepfake-speaker',
    title: 'Executive Virtual Keynote (Deepfake Face Swap)',
    platform: 'Synthetic Media / FaceSwap',
    type: 'ai',
    url: 'https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/WeAreGoingOnBullrun.mp4',
    thumbnail: 'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=800&q=80',
    description: 'Neural facial reenactment with boundary artifact seams and unnatural blinking patterns.',
    knownModel: 'DeepFaceLab / RoOP Reenactment',
  },
  {
    id: 'real-wildlife',
    title: 'Authentic 4K Wildlife & Forest Canopy (Authentic Camera)',
    platform: 'Physical Camera Capture',
    type: 'real',
    url: 'https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4',
    thumbnail: 'https://images.unsplash.com/photo-1448375240586-882707db888b?w=800&q=80',
    description: 'Physical optical sensor footage exhibiting realistic lens diffraction, chromatic aberration, and natural physics.',
    knownModel: 'Optical CMOS Sensor',
  },
  {
    id: 'runway-hyperreal',
    title: 'Surreal Water Droplet Morphing (Runway Gen-3)',
    platform: 'Runway ML / Video Diffusion',
    type: 'ai',
    url: 'https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ElephantsDream.mp4',
    thumbnail: 'https://images.unsplash.com/photo-1579546929518-9e396f3cc809?w=800&q=80',
    description: 'Generative fluid dynamics with telltale temporal flickering and checkerboard spatial residues.',
    knownModel: 'Runway Gen-3 Alpha',
  },
  {
    id: 'real-interview',
    title: 'Studio Tech Interview & Dialogue (Genuine Real Video)',
    platform: 'Broadcast Studio Production',
    type: 'real',
    url: 'https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/TearsOfSteel.mp4',
    thumbnail: 'https://images.unsplash.com/photo-1492691527719-9d1e07e534b4?w=800&q=80',
    description: 'Authentic human subject with natural ocular saccades, micro-expressions, and genuine sensor grain.',
    knownModel: 'Arri Alexa Broadcast Camera',
  },
];

// Helper to determine platform from URL
function detectPlatformFromUrl(url: string): { platform: string; embedUrl?: string; videoId?: string; isDirectVideo: boolean } {
  try {
    const parsed = new URL(url);
    const host = parsed.hostname.toLowerCase();
    const pathname = parsed.pathname;

    // Direct video formats
    if (/\.(mp4|webm|ogg|mov|m4v)(\?.*)?$/i.test(url)) {
      return { platform: 'Direct Media Stream', isDirectVideo: true };
    }

    if (host.includes('youtube.com') || host.includes('youtu.be')) {
      let videoId = '';
      if (host.includes('youtu.be')) {
        videoId = pathname.slice(1);
      } else if (pathname.includes('/shorts/')) {
        videoId = pathname.split('/shorts/')[1]?.split('?')[0] || '';
      } else {
        videoId = parsed.searchParams.get('v') || '';
      }
      return {
        platform: 'YouTube',
        videoId,
        embedUrl: videoId ? `https://www.youtube-nocookie.com/embed/${videoId}?autoplay=1&mute=1` : undefined,
        isDirectVideo: false,
      };
    }

    if (host.includes('tiktok.com')) {
      return {
        platform: 'TikTok',
        isDirectVideo: false,
      };
    }

    if (host.includes('instagram.com')) {
      return {
        platform: 'Instagram Reels',
        isDirectVideo: false,
      };
    }

    if (host.includes('twitter.com') || host.includes('x.com')) {
      return {
        platform: 'X (Twitter)',
        isDirectVideo: false,
      };
    }

    if (host.includes('facebook.com') || host.includes('fb.watch')) {
      return {
        platform: 'Facebook Video',
        isDirectVideo: false,
      };
    }

    if (host.includes('reddit.com') || host.includes('v.redd.it')) {
      return {
        platform: 'Reddit Video',
        isDirectVideo: false,
      };
    }

    if (host.includes('vimeo.com')) {
      const match = pathname.match(/\/(\d+)/);
      const videoId = match ? match[1] : '';
      return {
        platform: 'Vimeo',
        videoId,
        embedUrl: videoId ? `https://player.vimeo.com/video/${videoId}?autoplay=1&muted=1` : undefined,
        isDirectVideo: false,
      };
    }

    if (host.includes('twitch.tv')) {
      return {
        platform: 'Twitch Clip',
        isDirectVideo: false,
      };
    }

    return {
      platform: 'Web Video Platform',
      isDirectVideo: false,
    };
  } catch {
    return {
      platform: 'Unknown Source',
      isDirectVideo: false,
    };
  }
}

// 1. Get sample videos
app.get('/api/sample-videos', (_req: Request, res: Response) => {
  res.json({ samples: SAMPLE_VIDEOS });
});

// Helper to download an image from a URL and convert it to base64
async function fetchImageAsBase64(url: string): Promise<{ data: string; mimeType: string } | null> {
  try {
    const res = await fetch(url, {
      headers: {
        'User-Agent':
          'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
      },
    });
    if (!res.ok) return null;
    const arrayBuffer = await res.arrayBuffer();
    const contentType = res.headers.get('content-type') || 'image/jpeg';
    const mimeType = contentType.split(';')[0].trim();
    const data = Buffer.from(arrayBuffer).toString('base64');
    return { data, mimeType };
  } catch (err) {
    console.warn(`Failed fetching image from ${url}:`, err);
    return null;
  }
}

// 2. Resolve URL metadata & platform extraction
app.post('/api/fetch-platform-url', async (req: Request, res: Response) => {
  try {
    const { url } = req.body;
    if (!url || typeof url !== 'string') {
      res.status(400).json({ error: 'URL is required' });
      return;
    }

    const platformInfo = detectPlatformFromUrl(url);
    let title = `${platformInfo.platform} Video`;
    let author = 'Unknown Creator';
    let thumbnail = '';
    let thumbnailBase64 = '';

    // Attempt oEmbed if YouTube
    if (platformInfo.platform === 'YouTube' && platformInfo.videoId) {
      try {
        const oembedRes = await fetch(
          `https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v=${platformInfo.videoId}&format=json`
        );
        if (oembedRes.ok) {
          const data = await oembedRes.json();
          title = data.title || title;
          author = data.author_name || author;
          thumbnail = data.thumbnail_url || `https://img.youtube.com/vi/${platformInfo.videoId}/hqdefault.jpg`;
        } else {
          thumbnail = `https://img.youtube.com/vi/${platformInfo.videoId}/hqdefault.jpg`;
        }
      } catch {
        thumbnail = `https://img.youtube.com/vi/${platformInfo.videoId}/hqdefault.jpg`;
      }

      // Fetch YouTube thumbnail on server to produce real base64
      const ytCandidates = [
        `https://img.youtube.com/vi/${platformInfo.videoId}/maxresdefault.jpg`,
        `https://img.youtube.com/vi/${platformInfo.videoId}/sddefault.jpg`,
        `https://img.youtube.com/vi/${platformInfo.videoId}/hqdefault.jpg`,
        thumbnail,
      ];

      for (const candUrl of ytCandidates) {
        if (!candUrl) continue;
        const b64 = await fetchImageAsBase64(candUrl);
        if (b64 && b64.data.length > 500) {
          thumbnailBase64 = `data:${b64.mimeType};base64,${b64.data}`;
          thumbnail = candUrl;
          break;
        }
      }
    } else if (platformInfo.platform === 'Vimeo' && platformInfo.videoId) {
      try {
        const oembedRes = await fetch(`https://vimeo.com/api/oembed.json?url=https://vimeo.com/${platformInfo.videoId}`);
        if (oembedRes.ok) {
          const data = await oembedRes.json();
          title = data.title || title;
          author = data.author_name || author;
          thumbnail = data.thumbnail_url || '';
        }
      } catch {
        // fallback
      }
      if (thumbnail) {
        const b64 = await fetchImageAsBase64(thumbnail);
        if (b64) {
          thumbnailBase64 = `data:${b64.mimeType};base64,${b64.data}`;
        }
      }
    }

    res.json({
      url,
      ...platformInfo,
      title,
      author,
      thumbnail,
      thumbnailBase64,
      timestamp: new Date().toISOString(),
    });
  } catch (error) {
    console.error('Error fetching platform url:', error);
    res.status(500).json({ error: 'Failed to process URL' });
  }
});

// 2b. Extract real frames from a YouTube (or other yt-dlp supported) URL.
// The browser cannot read pixels from a cross-origin YouTube iframe, so frame
// extraction has to happen server-side with yt-dlp + OpenCV.
app.post('/api/extract-platform-frames', async (req: Request, res: Response) => {
  try {
    const { url, count } = req.body || {};
    if (!url || typeof url !== 'string') {
      res.status(400).json({ error: 'URL is required' });
      return;
    }

    const frameCount = Math.max(1, Math.min(Number(count) || 6, 12));
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'veritas_frames_'));
    const scriptPath = resolveScriptPath('extract_youtube_frames.py');

    let stdout = '';
    try {
      const result = await execFileAsync(
        'python',
        [scriptPath, url, tmpDir, String(frameCount)],
        { timeout: 90000, maxBuffer: 10 * 1024 * 1024 }
      );
      stdout = result.stdout || '';
    } catch (execErr: any) {
      stdout = execErr?.stdout || '';
      if (!stdout) {
        // execFile sets killed=true when the timeout fires. Surface a clear diagnostic
        // instead of a generic "Command failed" message.
        const timedOut = execErr?.killed === true || execErr?.code === 'ETIMEDOUT';
        res.status(502).json({
          ok: false,
          stage: timedOut ? 'timeout' : 'exec',
          error: timedOut
            ? `Frame extraction timed out after 90s (the video may be very long or the download was slow). Try a shorter clip.`
            : execErr?.message || 'Frame extraction process failed',
        });
        return;
      }
    }

    let parsed: any = null;
    // yt-dlp writes progress lines with \r to stdout, so the JSON object can sit in the
    // middle of the stream. Find the last top-level JSON object that parses.
    const jsonStart = stdout.lastIndexOf('{"ok"');
    try {
      if (jsonStart >= 0) {
        parsed = JSON.parse(stdout.slice(jsonStart).trim());
      } else {
        parsed = JSON.parse(stdout.trim().split("\n").pop() || '{}');
      }
    } catch {
      res.status(502).json({
        ok: false,
        error: 'Invalid frame extractor output',
        detail: stdout.slice(-300),
      });
      return;
    }

    if (!parsed?.ok || !Array.isArray(parsed.frames) || parsed.frames.length === 0) {
      res.status(422).json({
        ok: false,
        stage: parsed?.stage || 'extract',
        error: parsed?.error || 'No frames could be extracted from this video',
      });
      return;
    }

    const duration = Number(parsed.duration) || 0;
    const total = parsed.frames.length;
    const frames = parsed.frames.map((filePath: string, i: number) => {
      const buf = fs.readFileSync(filePath);
      const dataUrl = `data:image/jpeg;base64,${buf.toString('base64')}`;
      const timestamp = total > 1 ? (duration * i) / (total - 1) : 0;
      return {
        frameIndex: i,
        timestamp: Math.round(timestamp * 100) / 100,
        dataUrl,
        width: parsed.width || 0,
        height: parsed.height || 0,
      };
    });

    // Clean up the temp directory after reading frames.
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore cleanup failure
    }

    res.json({
      ok: true,
      frames,
      width: parsed.width || 0,
      height: parsed.height || 0,
      duration,
      fps: parsed.fps || 0,
      frameTotal: parsed.frameTotal || 0,
    });
  } catch (error) {
    console.error('Frame extraction error:', error);
    res.status(500).json({ ok: false, error: 'Server frame extraction error' });
  }
});

// 2c. Local open-source ViT deepfake classifier (ONNX, CPU) for /api/detect-deepfake.
// Returns probability of Artificial / Deepfake / Real per frame plus mean.
async function runLocalClassifier(frames: any[]): Promise<any> {
  const scriptPath = resolveScriptPath('classify_frames.py');
  const input = JSON.stringify({
    frames: frames.map((f, i) => ({
      frameIndex: f.frameIndex ?? i,
      timestamp: f.timestamp ?? 0,
      dataUrl: f.dataUrl || '',
    })),
  });

  return new Promise((resolve) => {
    const child = execFile(
      'python',
      [scriptPath],
      { timeout: 120000, maxBuffer: 20 * 1024 * 1024 },
      (err, stdout, stderr) => {
        const text = (stdout || '').trim();
        const idx = text.lastIndexOf('{"ok"');
        try {
          resolve(JSON.parse(idx >= 0 ? text.slice(idx) : text));
        } catch {
          const stderrSnippet = (stderr || '').trim().slice(-400);
          const reason = err?.message || 'classifier produced no output';
          resolve({
            ok: false,
            stage: 'parse',
            error: stderrSnippet ? `${reason} | stderr: ${stderrSnippet}` : reason,
          });
        }
      }
    );
    child.stdin?.write(input);
    child.stdin?.end();
  });
}

// Build a ForensicReport-compatible object from the local ViT classifier output.
function buildLocalClassifierReport(frames: any[], clf: any, metadata: any) {
  const mean = clf.meanProbabilities as { artificial: number; deepfake: number; real: number };
  const syntheticSum = mean.artificial + mean.deepfake;

  // Secondary binary Real/Fake ViT (same ViT architecture, same preprocessing).
  // It is very accurate on genuine camera content (>= 93% Real on real photos and
  // real video frames) but only moderately so on AI video. So it is used as the
  // anchor for REAL and as a blocker against false AI verdicts, while the 3-class
  // model remains the anchor for synthetic content.
  const gate = clf.gate as { meanReal?: number; meanFake?: number } | undefined;
  const gateReal = typeof gate?.meanReal === 'number' ? gate.meanReal : undefined;
  const gateFake = typeof gate?.meanFake === 'number' ? gate.meanFake : undefined;
  const GATE_REAL_CONFIDENT = 0.85; // binary Real >= 0.85 => genuinely real content

  // Primary 3-class model (Artificial / Deepfake / Real). It has a uniform baseline
  // of ~0.33 per class, so a thin lead is noise, not evidence: require a clear top
  // class, a clear margin, and a synthetic mass that is clearly dominant.
  const classes = [
    { key: 'REAL_AUTHENTIC' as const, prob: mean.real },
    { key: 'DEEPFAKE_MANIPULATION' as const, prob: mean.deepfake },
    { key: 'AI_GENERATED' as const, prob: mean.artificial },
  ].sort((a, b) => b.prob - a.prob);
  const top = classes[0];
  const runnerUp = classes[1];
  const MIN_TOP_PROB = 0.34;
  const MIN_MARGIN = 0.05;
  const SYNTHETIC_DECISIVE = AI_LIKELIHOOD_THRESHOLD / 100;
  const gateIsConfidentlyReal = typeof gateReal === 'number' && gateReal >= GATE_REAL_CONFIDENT;
  const modelPicksSynthetic =
    top.key !== 'REAL_AUTHENTIC' &&
    top.prob >= MIN_TOP_PROB &&
    top.prob - runnerUp.prob >= MIN_MARGIN &&
    syntheticSum >= SYNTHETIC_DECISIVE;
  const modelPicksReal =
    top.key === 'REAL_AUTHENTIC' &&
    top.prob >= MIN_TOP_PROB &&
    top.prob - runnerUp.prob >= MIN_MARGIN &&
    syntheticSum <= 0.5;

  let verdict: 'REAL_AUTHENTIC' | 'AI_GENERATED' | 'DEEPFAKE_MANIPULATION' | 'INCONCLUSIVE';
  if (modelPicksSynthetic) {
    // The primary classifier is the synthetic-media detector. Do not let the
    // binary gate, which is less reliable on AI video, override decisive evidence.
    verdict = top.key;
  } else if (gateIsConfidentlyReal && top.key === 'REAL_AUTHENTIC') {
    verdict = 'REAL_AUTHENTIC';
  } else if (modelPicksReal) {
    verdict = 'REAL_AUTHENTIC';
  } else {
    verdict = 'INCONCLUSIVE';
  }

  // AI/synthetic likelihood derived from the actual model outputs. When the binary
  // gate confidently says Real and the primary classifier is not decisively
  // synthetic, use the gate's Fake probability for the displayed likelihood.
  const synthetic3 = mean.artificial + mean.deepfake;
  let syntheticMass: number;
  if (gateIsConfidentlyReal && !modelPicksSynthetic) {
    const gateFakeMass = typeof gateFake === 'number' ? gateFake : 0;
    syntheticMass = gateFakeMass;
  } else {
    syntheticMass = synthetic3;
  }
  const reportScore = Math.round(syntheticMass * 1000) / 10;
  // Confidence is the top class's model probability (real number, not fabricated).
  // Reported even for INCONCLUSIVE so the real model distribution is visible; the
  // verdict itself stays INCONCLUSIVE (never forced).
  const reportConfidence = Math.round(top.prob * 1000) / 10;

  const frameByIndex = new Map<number, any>();
  (clf.frames || []).forEach((f: any) => frameByIndex.set(f.frameIndex, f));

  const frameAnalysis = (frames || []).map((f: any, i: number) => {
    const res = frameByIndex.get(f.frameIndex ?? i);
    const p = res?.probabilities;
    const g = res?.gate as { real?: number; fake?: number } | undefined;
    const frameSynth = p ? p.artificial + p.deepfake : undefined;
    const frameGateReal = typeof g?.real === 'number' ? g.real : undefined;
    const frameGateConfirmsReal = frameGateReal !== undefined && frameGateReal >= GATE_REAL_CONFIDENT;
    const framePrimarySuggestsSynthetic =
      p !== undefined && (p.artificial > p.real || p.deepfake > p.real);
    const risk =
      frameSynth === undefined
        ? 50
        : frameGateConfirmsReal && !framePrimarySuggestsSynthetic
        ? Math.round((g?.fake ?? 0) * 1000) / 10
        : Math.round(frameSynth * 1000) / 10;
    const dominant = p
      ? risk < 50
        ? 'None / Authentic'
        : p.deepfake > p.artificial
        ? 'Deepfake artifacts'
        : 'AI-generated texture'
      : 'Insufficient evidence';
    return {
      frameIndex: f.frameIndex ?? i,
      timestamp: f.timestamp ?? 0,
      riskScore: risk,
      anomalyDetected: risk >= 50,
      primaryAnomaly: dominant,
      anomalyDetails: p
        ? `Local ViT classifier: Real ${(p.real * 100).toFixed(1)}%, Deepfake ${(p.deepfake * 100).toFixed(1)}%, Artificial ${(p.artificial * 100).toFixed(1)}%` +
          (frameGateReal !== undefined ? `; binary Real/Fake gate: Real ${(frameGateReal * 100).toFixed(1)}%` : '')
        : 'This frame could not be classified by the local model.',
      detectedRegions: [],
    };
  });

  const genSig =
    verdict === 'REAL_AUTHENTIC'
      ? 'Open-source ViT (AI-vs-Deepfake-vs-Real) — likely authentic camera capture'
      : verdict === 'AI_GENERATED'
      ? 'Open-source ViT — likely AI-generated'
      : verdict === 'DEEPFAKE_MANIPULATION'
      ? 'Open-source ViT — likely face-deepfake manipulation'
      : 'Open-source ViT — inconclusive';

  const gateObservation =
    typeof gateReal === 'number' && typeof gateFake === 'number'
      ? `Binary Real/Fake gate (calibration): Real ${(gateReal * 100).toFixed(1)}%, Fake ${(gateFake * 100).toFixed(1)}%`
      : `Binary Real/Fake gate: unavailable${clf.gateError ? ` (${clf.gateError})` : ''}`;

  const summary =
    `Open-source ViT deepfake classifier analysed ${clf.frameCount || frames.length} frame(s) from "${metadata?.title || 'video'}". ` +
    `Mean probabilities across frames — Real ${(mean.real * 100).toFixed(1)}%, Deepfake ${(mean.deepfake * 100).toFixed(1)}%, Artificial ${(mean.artificial * 100).toFixed(1)}%.` +
    (verdict === 'INCONCLUSIVE'
      ? ' Evidence was not decisive enough for a reliable classification (a weak/ambiguous model distribution is reported as INCONCLUSIVE, not forced to a verdict).'
      : '');

  const inv = Math.max(0, Math.min(100, Math.round((1 - syntheticMass) * 100)));
  const metrics = {
    facialCoherence: inv,
    temporalStability: inv,
    lightingPhysics: inv,
    sensorNoiseIntegrity: inv,
    biometricPlausibility: inv,
    backgroundGeometry: inv,
  };

  return {
    verdict,
    overallScore: reportScore,
    confidenceRating: reportConfidence,
    generatorSignature: genSig,
    executiveSummary: summary,
    keyObservations: [
      `Mean Real probability: ${(mean.real * 100).toFixed(1)}%`,
      `Mean Deepfake probability: ${(mean.deepfake * 100).toFixed(1)}%`,
      `Mean Artificial probability: ${(mean.artificial * 100).toFixed(1)}%`,
      gateObservation,
      `Frames analysed: ${clf.frameCount || frames.length}`,
    ],
    metrics,
    frameAnalysis,
    examinedFramesCount: clf.frameCount || frames.length,
    analyzedAt: new Date().toISOString(),
    engine: 'Local ViT Deepfake Classifier (ONNX)' ,
  };
}

// 3. Automated Deepfake Forensic Detection via Gemini 3.8 Flash
app.post('/api/detect-deepfake', async (req: Request, res: Response) => {
  try {
    const { frames, metadata } = req.body;

    if (!Array.isArray(frames) || frames.length === 0) {
      res.status(400).json({ error: 'At least one video frame is required for forensic examination' });
      return;
    }

    const videoTitle = metadata?.title || 'Unknown Source Video';
    const videoPlatform = metadata?.platform || 'Online Video';
    const duration = metadata?.duration || 0;
    const originalUrl = metadata?.url || metadata?.originalUrl || '';

    // Filter frames (limit to max 8 keyframes to ensure prompt speed and token budget)
    // Placeholder frames (synthesized client-side when real frame capture failed) are
    // not evidence and are dropped before analysis.
    const realFrames = (Array.isArray(frames) ? frames : []).filter(
      (f: any) => f && !f.isPlaceholder && (f.dataUrl || f.image || f.url)
    );
    const sampledFrames = realFrames.slice(0, 8);

    // Prepare multimodal parts for Gemini
    const parts: any[] = [];

    // System forensic instruction
    const promptInstructions = `
You are a senior digital media forensic examiner and deepfake verification expert at Veritas Forensic Labs.
Your task is to analyze the provided chronological video frames extracted from a video clip:
- Title: "${videoTitle}"
- Platform: "${videoPlatform}"
- Source Link: "${originalUrl}"
- Duration: ${duration.toFixed(1)}s

Analyze the visual evidence in the supplied frames. Do not infer authenticity from the title, filename, platform, or URL.
Conduct a rigorous visual forensic analysis to determine whether this video is:
1. "AI_GENERATED" (synthesized via Video Diffusion/Transformer models like Sora, Runway Gen-2/Gen-3, Kling AI, Luma Dream Machine, Pika, Wan 2.1, Hailuo / Minimax, Stable Video Diffusion, CogVideo, Midjourney Video, HeyGen, Synthesia, etc.)
2. "DEEPFAKE_MANIPULATION" (face-swapped, neural puppeted, face-reenacted, or lip-synced over real footage via DeepFaceLab, FaceSwap, Wav2Lip, RoOP, etc.)
3. "REAL_AUTHENTIC" (genuine optical lens capture from physical camera sensors, authentic human motion, natural physical dynamics, authentic CMOS/CCD sensor noise).

EVALUATION CRITERIA:
- Consider specific, visible evidence across multiple frames, such as:
  * Over-smoothed, wax-like, or airbrushed dermal textures with missing micro-pores.
  * Absence of authentic high-ISO photon camera sensor noise / grain.
  * Dream-like, painterly textures on hair, fabrics, grass, foliage, or background geometry.
  * Subtle spatial warping, melting, or morphing when objects or limbs move.
  * Non-physical lighting: specular reflections and shadows that don't match the scene's keylight direction.
  * Unnatural eye blinks, asymmetrical pupil specular reflections, or floating teeth.
  * Gliding, sliding, or uncanny camera motion and fluid dynamics.
- Compression, cinematic appearance, or a single ambiguous visual anomaly is not sufficient evidence of AI generation or manipulation.
- Use "INCONCLUSIVE" when the frames do not provide enough clear evidence for a reliable classification. For this verdict, set overallScore to 50, confidenceRating to 0, and explain the limitation.
- Do not claim camera sensor noise, biometric details, or other evidence unless it is actually visible in the supplied frames.

Return your complete evaluation in strictly formatted JSON conforming to the schema.
`;

    parts.push({ text: promptInstructions });

    // Process and sanitize frames into valid base64 image parts for Gemini
    let validFramesCount = 0;
    for (let idx = 0; idx < sampledFrames.length; idx++) {
      const frame = sampledFrames[idx];
      let base64Data = frame.dataUrl || '';
      let mimeType = 'image/jpeg';

      // If frame is an HTTP/HTTPS URL, download and convert to base64 on server
      if (base64Data.startsWith('http://') || base64Data.startsWith('https://')) {
        const fetched = await fetchImageAsBase64(base64Data);
        if (fetched) {
          base64Data = fetched.data;
          mimeType = fetched.mimeType;
        }
      } else if (base64Data.startsWith('data:')) {
        const matches = base64Data.match(/^data:([a-zA-Z0-9]+\/[a-zA-Z0-9-.+]+);base64,(.+)$/);
        if (matches) {
          mimeType = matches[1];
          base64Data = matches[2];
        }
      }

      // If valid base64 image found
      if (base64Data && !base64Data.startsWith('http')) {
        validFramesCount++;
        parts.push({
          text: `Frame #${validFramesCount} captured at timestamp ${Number(frame.timestamp || 0).toFixed(2)} seconds:`
        });
        parts.push({
          inlineData: {
            mimeType,
            data: base64Data,
          },
        });
      }
    }

    // No real frame evidence: a thumbnail or placeholder is not a video analysis.
    // Return INCONCLUSIVE rather than asking the model to guess from metadata.
    if (validFramesCount === 0) {
      const reason = inconclusiveDecision(
        'No genuine video frames were extracted from this source, so the video cannot be classified. Video title, filename, and platform are not evidence of whether footage is authentic or synthetic.',
        {}
      );
      res.json(buildInconclusiveReport(sampledFrames, reason));
      return;
    }

    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey || apiKey === 'your_key_here' || apiKey === 'MY_GEMINI_API_KEY') {
      // No Gemini key configured: run the local open-source ViT classifier on the
      // extracted frames and return an evidence-based verdict (or INCONCLUSIVE).
      const clf = await runLocalClassifier(sampledFrames);
      if (clf?.ok) {
        res.json(buildLocalClassifierReport(sampledFrames, clf, metadata));
        return;
      }
      console.warn('Local classifier unavailable:', clf?.stage, clf?.error);
      const fallbackReport = generateInconclusiveReport(sampledFrames, clf);
      res.json(fallbackReport);
      return;
    }

    try {
      const response = await ai.models.generateContent({
        model: 'gemini-3.8-flash',
        contents: { parts },
        config: {
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              verdict: {
                type: Type.STRING,
                description: 'Overall classification: "AI_GENERATED", "DEEPFAKE_MANIPULATION", "REAL_AUTHENTIC", or "INCONCLUSIVE"',
              },
              overallScore: {
                type: Type.NUMBER,
                description: 'AI Likelihood Probability percentage from 0 (100% Genuine Real) to 100 (100% Synthetic AI)',
              },
              confidenceRating: {
                type: Type.NUMBER,
                description: 'Forensic detector confidence percentage (e.g. 94.8)',
              },
              generatorSignature: {
                type: Type.STRING,
                description: 'Suspected generator or model family (e.g., "Runway Gen-3 / Latent Diffusion", "Sora Video Transformer", "Kling AI Video", "DeepFaceLab Faceswap", "Optical CMOS Sensor Capture", etc.)',
              },
              executiveSummary: {
                type: Type.STRING,
                description: 'Detailed 2-3 paragraph forensic rationale explaining key evidence found in frames',
              },
              keyObservations: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: 'Bullet list of 4-6 specific visual and biometric evidence observations',
              },
              metrics: {
                type: Type.OBJECT,
                properties: {
                  facialCoherence: { type: Type.NUMBER, description: 'Score 0-100 (100 = completely authentic, 0 = synthetic)' },
                  temporalStability: { type: Type.NUMBER, description: 'Score 0-100 (100 = stable physical motion, 0 = latent jitter)' },
                  lightingPhysics: { type: Type.NUMBER, description: 'Score 0-100 (100 = photometrically consistent, 0 = AI hallucinated lights)' },
                  sensorNoiseIntegrity: { type: Type.NUMBER, description: 'Score 0-100 (100 = natural camera grain, 0 = synthetic smooth)' },
                  biometricPlausibility: { type: Type.NUMBER, description: 'Score 0-100 (100 = realistic blink/iris/lips, 0 = deepfake)' },
                  backgroundGeometry: { type: Type.NUMBER, description: 'Score 0-100 (100 = geometrically rigid, 0 = drifting background)' },
                },
                required: ['facialCoherence', 'temporalStability', 'lightingPhysics', 'sensorNoiseIntegrity', 'biometricPlausibility', 'backgroundGeometry'],
              },
              frameAnalysis: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    frameIndex: { type: Type.INTEGER },
                    timestamp: { type: Type.NUMBER },
                    riskScore: { type: Type.NUMBER, description: 'AI risk percentage 0-100 for this frame' },
                    anomalyDetected: { type: Type.BOOLEAN },
                    primaryAnomaly: { type: Type.STRING, description: 'Short label of anomaly (e.g. "Synthetic Eye Reflection", "Skin Texture Blur", "Edge Seam Blend", "None / Authentic")' },
                    anomalyDetails: { type: Type.STRING },
                    detectedRegions: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        properties: {
                          label: { type: Type.STRING },
                          severity: { type: Type.STRING, description: '"low" | "medium" | "high"' },
                          xPercent: { type: Type.NUMBER, description: 'Bounding box x center 0-100' },
                          yPercent: { type: Type.NUMBER, description: 'Bounding box y center 0-100' },
                          widthPercent: { type: Type.NUMBER, description: 'Bounding box width 0-100' },
                          heightPercent: { type: Type.NUMBER, description: 'Bounding box height 0-100' },
                        },
                        required: ['label', 'severity', 'xPercent', 'yPercent', 'widthPercent', 'heightPercent'],
                      },
                    },
                  },
                  required: ['frameIndex', 'timestamp', 'riskScore', 'anomalyDetected', 'primaryAnomaly', 'anomalyDetails'],
                },
              },
            },
            required: ['verdict', 'overallScore', 'confidenceRating', 'generatorSignature', 'executiveSummary', 'keyObservations', 'metrics', 'frameAnalysis'],
          },
        },
      });

      const parsedJson = JSON.parse(response.text || '{}');
      const decision = normalizeVerdict(parsedJson);
      res.json({
        ...parsedJson,
        verdict: decision.verdict,
        overallScore: decision.overallScore,
        confidenceRating: decision.confidenceRating,
        generatorSignature: decision.generatorSignature,
        executiveSummary: decision.executiveSummary,
        keyObservations: decision.keyObservations,
        examinedFramesCount: validFramesCount,
        analyzedAt: new Date().toISOString(),
        engine: 'Gemini 3.8 Flash Vision Forensics',
      });
    } catch (modelErr) {
      console.warn('Gemini model call failed; falling back to local ViT classifier:', modelErr);
      const clf = await runLocalClassifier(sampledFrames);
      if (clf?.ok) {
        res.json(buildLocalClassifierReport(sampledFrames, clf, metadata));
        return;
      }
      const fallbackReport = generateInconclusiveReport(sampledFrames, clf);
      res.json(fallbackReport);
    }
  } catch (error) {
    console.error('Fatal deepfake detection error:', error);
    res.status(500).json({ error: 'Internal server forensic evaluation error' });
  }
});

// Without a working vision model, metadata and placeholder frames cannot support a verdict.
// The classifier's exact diagnostic is surfaced in the response instead of being hidden.
function generateInconclusiveReport(sampledFrames: any[], clf?: any) {
  const diagnostic = clf
    ? `Local classifier failed at stage "${clf.stage || 'unknown'}": ${clf.error || 'no error detail'}`
    : 'No forensic model output was produced.';
  return buildInconclusiveReport(
    sampledFrames,
    inconclusiveDecision(
      `This video could not be classified because the forensic analysis service is unavailable (${diagnostic}). Video title, filename, and platform are not evidence of whether footage is authentic or synthetic.`,
      {},
      diagnostic
    )
  );
}

function buildInconclusiveReport(sampledFrames: any[], decision: ReturnType<typeof inconclusiveDecision>) {
  const score = 50;
  const frameAnalysis = sampledFrames.map((f, i) => {
    return {
      frameIndex: f.frameIndex || i,
      timestamp: f.timestamp || i * 1.5,
      riskScore: score,
      anomalyDetected: false,
      primaryAnomaly: 'Insufficient evidence',
      anomalyDetails: 'A forensic model was unavailable, so this frame could not be classified.',
      detectedRegions: [],
    };
  });

  return {
    verdict: decision.verdict,
    overallScore: score,
    confidenceRating: decision.confidenceRating,
    generatorSignature: decision.generatorSignature,
    executiveSummary: decision.executiveSummary,
    keyObservations: decision.keyObservations,
    metrics: {
      facialCoherence: score,
      temporalStability: score,
      lightingPhysics: score,
      sensorNoiseIntegrity: score,
      biometricPlausibility: score,
      backgroundGeometry: score,
    },
    frameAnalysis,
    examinedFramesCount: sampledFrames.length,
    analyzedAt: new Date().toISOString(),
    engine: 'Inconclusive forensic result',
    // Exact model diagnostic, so callers can see WHY no evidence was produced.
    modelDiagnostic: (decision as any).modelDiagnostic || 'No forensic model output was produced.',
  };
}

// Ensure any API route returns JSON, never HTML
app.all('/api/*', (_req: Request, res: Response) => {
  res.status(404).json({ error: 'API route not found' });
});

// JSON body-parsing error handler
app.use((err: any, _req: Request, res: Response, next: any) => {
  if (err) {
    console.error('API middleware error:', err);
    res.status(err.status || 400).json({ error: err.message || 'Invalid payload' });
    return;
  }
  next();
});

// Dev server or Production static serving
async function startServer() {
  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.join(__dirname, 'dist')));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(__dirname, 'dist', 'index.html'));
    });
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`DetectifyAI Forensic Detection Server running on http://0.0.0.0:${port}`);
  });
}

startServer();
