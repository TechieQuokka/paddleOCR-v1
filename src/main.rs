use clap::Parser;
use image::{Rgb, RgbImage};
use imageproc::drawing::draw_line_segment_mut;
use ab_glyph::{FontArc, PxScale};

use oar_ocr::core::config::onnx::{OrtExecutionProvider, OrtSessionConfig};
use oar_ocr::prelude::*;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;
use walkdir::WalkDir;

// ── CLI ───────────────────────────────────────────────────────────────────────
#[derive(Parser)]
#[command(name = "sroie-ocr", about = "SROIE Benchmark — oar-ocr (Rust)")]
struct Cli {
    #[arg(long, default_value = "test")]
    split: String,

    #[arg(long, default_value = "/home/david/Documents/python/laboratory/machine-learning/deep-learning/ocr/image/receipt_ocr_v3/data/SROIE2019")]
    data_root: String,

    #[arg(long, default_value = "./models")]
    model_dir: String,

    #[arg(long, default_value = "./results")]
    output_dir: String,

    #[arg(long, default_value_t = -1)]
    max_images: i32,

    #[arg(long, default_value_t = 0.3)]
    iou_thresh: f32,

    #[arg(long, default_value_t = 0.5)]
    rec_score_thresh: f32,

    #[arg(long, default_value_t = 8)]
    max_rec_batch: usize,

    #[arg(long, default_value_t = 16)]
    max_det_batch: usize,

    /// Run on single image instead of benchmark
    #[arg(long)]
    single_image: Option<String>,

    /// GT txt file path for visualization (used with --single-image)
    #[arg(long)]
    gt: Option<String>,

    /// Save visualization image to this path (used with --single-image)
    #[arg(long)]
    viz: Option<String>,

    /// Save viz for images with F1 below this threshold (benchmark mode, saves to output_dir/viz/)
    #[arg(long)]
    viz_threshold: Option<f32>,
}

// ── Data structures ───────────────────────────────────────────────────────────
#[derive(Debug, Clone)]
struct BBox {
    pts: [[f32; 2]; 4],
}

impl BBox {
    fn xywh(&self) -> (f32, f32, f32, f32) {
        let xs = self.pts.iter().map(|p| p[0]);
        let ys = self.pts.iter().map(|p| p[1]);
        let xmin = xs.clone().fold(f32::MAX, f32::min);
        let xmax = xs.fold(f32::MIN, f32::max);
        let ymin = ys.clone().fold(f32::MAX, f32::min);
        let ymax = ys.fold(f32::MIN, f32::max);
        (xmin, ymin, xmax, ymax)
    }

    fn iou(&self, other: &BBox) -> f32 {
        let (x1, y1, x2, y2) = self.xywh();
        let (x3, y3, x4, y4) = other.xywh();
        let ix1 = x1.max(x3);
        let iy1 = y1.max(y3);
        let ix2 = x2.min(x4);
        let iy2 = y2.min(y4);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        let area1 = (x2 - x1) * (y2 - y1);
        let area2 = (x4 - x3) * (y4 - y3);
        let union = area1 + area2 - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    }
}

#[derive(Debug, Clone)]
struct OcrLine {
    bbox: BBox,
    text: String,
    confidence: f32,
}

#[derive(Debug, Clone)]
struct GtLine {
    bbox: BBox,
    text: String,
}

// ── Metrics ───────────────────────────────────────────────────────────────────
fn normalize(text: &str) -> String {
    text.to_uppercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn edit_distance(s1: &[char], s2: &[char]) -> usize {
    let m = s1.len();
    let n = s2.len();
    let mut dp: Vec<usize> = (0..=n).collect();
    for i in 1..=m {
        let mut prev = dp[0];
        dp[0] = i;
        for j in 1..=n {
            let temp = dp[j];
            dp[j] = if s1[i - 1] == s2[j - 1] {
                prev
            } else {
                1 + prev.min(dp[j]).min(dp[j - 1])
            };
            prev = temp;
        }
    }
    dp[n]
}

fn cer(pred: &str, gt: &str) -> f32 {
    let gc: Vec<char> = gt.chars().collect();
    let pc: Vec<char> = pred.chars().collect();
    if gc.is_empty() {
        return if pc.is_empty() { 0.0 } else { 1.0 };
    }
    edit_distance(&pc, &gc) as f32 / gc.len() as f32
}

fn match_preds(
    preds: &[OcrLine],
    gts: &[GtLine],
    thresh: f32,
) -> (usize, usize, usize, Vec<f32>) {
    let mut matched_gt = vec![false; gts.len()];
    let mut tp = 0usize;
    let mut cer_scores = Vec::new();

    for pred in preds {
        let mut best_iou = 0.0f32;
        let mut best_idx = None;
        for (i, gt) in gts.iter().enumerate() {
            if matched_gt[i] { continue; }
            let iou = pred.bbox.iou(&gt.bbox);
            if iou > best_iou {
                best_iou = iou;
                best_idx = Some(i);
            }
        }
        if best_iou >= thresh {
            if let Some(idx) = best_idx {
                tp += 1;
                matched_gt[idx] = true;
                let p = normalize(&pred.text);
                let g = normalize(&gts[idx].text);
                cer_scores.push(cer(&p, &g));
            }
        }
    }

    let fp = preds.len() - tp;
    let fn_ = gts.len() - tp;
    (tp, fp, fn_, cer_scores)
}

fn match_preds_detail(
    preds: &[OcrLine],
    gts: &[GtLine],
    thresh: f32,
) -> (Vec<bool>, Vec<bool>) {
    let mut matched_gt = vec![false; gts.len()];
    let mut matched_pred = vec![false; preds.len()];

    for (pi, pred) in preds.iter().enumerate() {
        let mut best_iou = 0.0f32;
        let mut best_idx = None;
        for (gi, gt) in gts.iter().enumerate() {
            if matched_gt[gi] { continue; }
            let iou = pred.bbox.iou(&gt.bbox);
            if iou > best_iou { best_iou = iou; best_idx = Some(gi); }
        }
        if best_iou >= thresh {
            if let Some(gi) = best_idx {
                matched_gt[gi] = true;
                matched_pred[pi] = true;
            }
        }
    }
    (matched_gt, matched_pred)
}

// ── GT loader ─────────────────────────────────────────────────────────────────
fn load_gt(path: &Path) -> Vec<GtLine> {
    let Ok(content) = std::fs::read_to_string(path) else { return vec![] };
    content.lines().filter_map(|line| {
        let parts: Vec<&str> = line.splitn(9, ',').collect();
        if parts.len() < 9 { return None; }
        let coords: Vec<f32> = parts[..8].iter()
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        if coords.len() < 8 { return None; }
        Some(GtLine {
            bbox: BBox { pts: [
                [coords[0], coords[1]],
                [coords[2], coords[3]],
                [coords[4], coords[5]],
                [coords[6], coords[7]],
            ]},
            text: parts[8].trim().to_string(),
        })
    }).collect()
}

// ── OCR Engine ────────────────────────────────────────────────────────────────
struct Engine {
    ocr: OAROCR,
    rec_score_thresh: f32,
}

impl Engine {
    fn new(model_dir: &str, rec_score_thresh: f32, max_rec_batch: usize, _max_det_batch: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let det  = format!("{}/pp-ocrv5_server_det.onnx", model_dir);
        let rec  = format!("{}/pp-ocrv5_server_rec.onnx", model_dir);
        let dict = format!("{}/ppocrv5_dict.txt", model_dir);

        let ort_config = OrtSessionConfig::new()
            .with_execution_providers(vec![
                OrtExecutionProvider::CUDA {
                    device_id: Some(0),
                    gpu_mem_limit: None,
                    arena_extend_strategy: None,
                    cudnn_conv_algo_search: Some("Default".to_string()),
                    cudnn_conv_use_max_workspace: Some(true),
                },
                OrtExecutionProvider::CPU,
            ]);

        println!("  [Engine] Detection  : {}", det);
        println!("  [Engine] Recognition: {}", rec);
        println!("  [Engine] Dictionary : {}", dict);
        println!("  [Engine] Max rec batch: {}  |  CUDA GPU 0 + CPU fallback", max_rec_batch);

        let ocr = OAROCRBuilder::new(&det, &rec, &dict)
            .ort_session(ort_config)
            .region_batch_size(max_rec_batch)
            .build()?;

        println!("  [Engine] Models loaded.");
        Ok(Self { ocr, rec_score_thresh })
    }

    fn run(&self, image_path: &Path) -> Result<Vec<OcrLine>, Box<dyn std::error::Error>> {
        let image = load_image(image_path)?;
        let results = self.ocr.predict(vec![image])?;
        let lines = results[0].text_regions.iter().filter_map(|region| {
            let text = region.text.as_ref()?.as_ref().to_string();
            let confidence = region.confidence?;
            if confidence < self.rec_score_thresh { return None; }
            let pts_raw = &region.bounding_box.points;
            if pts_raw.len() < 4 { return None; }
            let pts = [
                [pts_raw[0].x, pts_raw[0].y],
                [pts_raw[1].x, pts_raw[1].y],
                [pts_raw[2].x, pts_raw[2].y],
                [pts_raw[3].x, pts_raw[3].y],
            ];
            Some(OcrLine { bbox: BBox { pts }, text, confidence })
        }).collect();
        Ok(lines)
    }
}

// ── Visualization ─────────────────────────────────────────────────────────────
fn draw_poly(img: &mut RgbImage, pts: &[[f32; 2]; 4], color: Rgb<u8>, thickness: u32) {
    for i in 0..4 {
        let p1 = pts[i];
        let p2 = pts[(i + 1) % 4];
        for t in 0..thickness {
            let offset = t as f32 - thickness as f32 / 2.0;
            draw_line_segment_mut(
                img,
                (p1[0] + offset, p1[1]),
                (p2[0] + offset, p2[1]),
                color,
            );
            draw_line_segment_mut(
                img,
                (p1[0], p1[1] + offset),
                (p2[0], p2[1] + offset),
                color,
            );
        }
    }
}

fn draw_label(img: &mut RgbImage, x: i32, y: i32, label: &str, color: Rgb<u8>, font: &FontArc) {
    use imageproc::drawing::draw_text_mut;
    let scale = PxScale::from(11.0);
    let y = (y - 13).max(0);
    draw_text_mut(img, color, x, y, scale, font, label);
}

fn visualize(
    image_path: &Path,
    preds: &[OcrLine],
    gts: &[GtLine],
    iou_thresh: f32,
    output_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut img = image::open(image_path)?.to_rgb8();

    let font_data = std::fs::read("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        .unwrap_or_else(|_| std::fs::read("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf").unwrap_or_default());
    let font = FontArc::try_from_vec(font_data).expect("font load failed");

    let (matched_gt, matched_pred) = match_preds_detail(preds, gts, iou_thresh);

    // GT: matched=초록, unmatched=빨강
    for (i, gt) in gts.iter().enumerate() {
        let color = if matched_gt[i] { Rgb([0u8, 210u8, 0u8]) } else { Rgb([255u8, 40u8, 40u8]) };
        draw_poly(&mut img, &gt.bbox.pts, color, 2);
        let label = format!("G{}:{}", i + 1, &gt.text.chars().take(18).collect::<String>());
        draw_label(&mut img, gt.bbox.pts[0][0] as i32, gt.bbox.pts[0][1] as i32, &label, color, &font);
    }

    // Pred: matched=파랑, unmatched=주황
    for (i, pred) in preds.iter().enumerate() {
        let color = if matched_pred[i] { Rgb([50u8, 120u8, 255u8]) } else { Rgb([255u8, 160u8, 0u8]) };
        draw_poly(&mut img, &pred.bbox.pts, color, 2);
        let label = format!("P{}:{}", i + 1, &pred.text.chars().take(18).collect::<String>());
        draw_label(&mut img, pred.bbox.pts[0][0] as i32, pred.bbox.pts[0][1] as i32 + 13, &label, color, &font);
    }

    img.save(output_path)?;
    println!("  [Viz] 저장: {}", output_path.display());
    println!("  [Viz] 초록=GT matched | 빨강=GT unmatched | 파랑=Pred matched | 주황=Pred unmatched");
    Ok(())
}

// ── JSON output ───────────────────────────────────────────────────────────────
#[derive(Serialize)]
struct Summary {
    model: String,
    dataset: String,
    num_images: usize,
    iou_thresh: f32,
    detection: Detection,
    recognition: Recognition,
    speed: Speed,
    per_image: Vec<ImageResult>,
}

#[derive(Serialize)]
struct Detection {
    micro_precision: f32,
    micro_recall: f32,
    micro_f1: f32,
    macro_f1: f32,
}

#[derive(Serialize)]
struct Recognition { mean_cer: f32 }

#[derive(Serialize)]
struct Speed { avg_ms: f32, fps: f32 }

#[derive(Serialize)]
struct ImageResult {
    name: String,
    f1: f32,
    cer: f32,
    precision: f32,
    recall: f32,
    num_pred: usize,
    num_gt: usize,
    ms: f32,
}

// ── Benchmark ─────────────────────────────────────────────────────────────────
fn run_benchmark(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let img_dir = PathBuf::from(&cli.data_root).join(&cli.split).join("img");
    let box_dir = PathBuf::from(&cli.data_root).join(&cli.split).join("box");
    let out_dir = PathBuf::from(&cli.output_dir);
    std::fs::create_dir_all(&out_dir)?;

    let mut images: Vec<PathBuf> = WalkDir::new(&img_dir)
        .max_depth(1).into_iter().filter_map(|e| e.ok())
        .filter(|e| { let ext = e.path().extension().and_then(|s| s.to_str()).unwrap_or(""); ext == "jpg" || ext == "png" })
        .map(|e| e.path().to_path_buf()).collect();
    images.sort();
    if cli.max_images > 0 { images.truncate(cli.max_images as usize); }

    println!("\n{}", "=".repeat(60));
    println!("  SROIE Benchmark — oar-ocr (Rust)");
    println!("  Split : {}  |  Images: {}", cli.split, images.len());
    println!("{}\n", "=".repeat(60));

    let engine = Engine::new(&cli.model_dir, cli.rec_score_thresh, cli.max_rec_batch, cli.max_det_batch)?;

    let mut all_tp = 0usize; let mut all_fp = 0usize; let mut all_fn = 0usize;
    let mut all_cer: Vec<f32> = Vec::new();
    let mut all_ms: Vec<f32> = Vec::new();
    let mut per_image: Vec<ImageResult> = Vec::new();
    let total = images.len();

    for (idx, img_path) in images.iter().enumerate() {
        let stem = img_path.file_stem().unwrap().to_str().unwrap();
        let box_path = box_dir.join(format!("{}.txt", stem));
        let gts = load_gt(&box_path);

        let t0 = Instant::now();
        let preds = engine.run(img_path)?;
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let (tp, fp, fn_, cer_scores) = match_preds(&preds, &gts, cli.iou_thresh);
        let prec = if tp + fp > 0 { tp as f32 / (tp + fp) as f32 } else { 0.0 };
        let rec  = if tp + fn_ > 0 { tp as f32 / (tp + fn_) as f32 } else { 0.0 };
        let f1   = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
        let mean_cer = if cer_scores.is_empty() { 1.0 } else { cer_scores.iter().sum::<f32>() / cer_scores.len() as f32 };

        all_tp += tp; all_fp += fp; all_fn += fn_;
        all_cer.push(mean_cer); all_ms.push(ms);

        println!("[{:3}/{:3}] {}  F1={:.3}  CER={:.3}  pred={}  gt={}  {:.0}ms",
            idx + 1, total, img_path.file_name().unwrap().to_str().unwrap(),
            f1, mean_cer, preds.len(), gts.len(), ms);

        // viz 저장
        if let Some(thresh) = cli.viz_threshold {
            if f1 < thresh {
                let viz_dir = out_dir.join("viz");
                std::fs::create_dir_all(&viz_dir).ok();
                let viz_path = viz_dir.join(format!("{}.jpg", stem));
                if let Err(e) = visualize(img_path, &preds, &gts, cli.iou_thresh, &viz_path) {
                    eprintln!("  [Viz] 실패: {}", e);
                }
            }
        }

        per_image.push(ImageResult {
            name: stem.to_string(),
            f1: (f1 * 10000.0).round() / 10000.0,
            cer: (mean_cer * 10000.0).round() / 10000.0,
            precision: (prec * 10000.0).round() / 10000.0,
            recall: (rec * 10000.0).round() / 10000.0,
            num_pred: preds.len(), num_gt: gts.len(),
            ms: (ms * 10.0).round() / 10.0,
        });
    }

    let micro_prec = if all_tp + all_fp > 0 { all_tp as f32 / (all_tp + all_fp) as f32 } else { 0.0 };
    let micro_rec  = if all_tp + all_fn > 0 { all_tp as f32 / (all_tp + all_fn) as f32 } else { 0.0 };
    let micro_f1   = if micro_prec + micro_rec > 0.0 { 2.0 * micro_prec * micro_rec / (micro_prec + micro_rec) } else { 0.0 };
    let macro_f1   = per_image.iter().map(|r| r.f1).sum::<f32>() / per_image.len() as f32;
    let mean_cer   = all_cer.iter().sum::<f32>() / all_cer.len() as f32;
    let avg_ms     = all_ms.iter().sum::<f32>() / all_ms.len() as f32;

    println!("\n{}", "=".repeat(60));
    println!("  RESULTS");
    println!("{}", "=".repeat(60));
    println!("  Detection  Micro-F1  : {:.4}", micro_f1);
    println!("             Macro-F1  : {:.4}", macro_f1);
    println!("             Precision : {:.4}", micro_prec);
    println!("             Recall    : {:.4}", micro_rec);
    println!("  Recognition Mean CER : {:.4}", mean_cer);
    println!("  Speed       Avg      : {:.1} ms/img  ({:.1} fps)", avg_ms, 1000.0 / avg_ms);
    println!("{}", "=".repeat(60));

    let summary = Summary {
        model: "oar-ocr (PP-OCRv5, Rust)".to_string(),
        dataset: format!("SROIE2019/{}", cli.split),
        num_images: per_image.len(),
        iou_thresh: cli.iou_thresh,
        detection: Detection {
            micro_precision: (micro_prec * 10000.0).round() / 10000.0,
            micro_recall:    (micro_rec  * 10000.0).round() / 10000.0,
            micro_f1:        (micro_f1   * 10000.0).round() / 10000.0,
            macro_f1:        (macro_f1   * 10000.0).round() / 10000.0,
        },
        recognition: Recognition { mean_cer: (mean_cer * 10000.0).round() / 10000.0 },
        speed: Speed { avg_ms: (avg_ms * 10.0).round() / 10.0, fps: (1000.0 / avg_ms * 10.0).round() / 10.0 },
        per_image,
    };

    let result_path = out_dir.join(format!("sroie_{}_results.json", cli.split));
    std::fs::write(&result_path, serde_json::to_string_pretty(&summary)?)?;
    println!("  Saved → {}", result_path.display());
    Ok(())
}

// ── Single image ──────────────────────────────────────────────────────────────
fn run_single(image_path: &str, cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::new(&cli.model_dir, cli.rec_score_thresh, cli.max_rec_batch, cli.max_det_batch)?;
    let t0 = Instant::now();
    let preds = engine.run(Path::new(image_path))?;
    let ms = t0.elapsed().as_secs_f32() * 1000.0;

    let gts: Vec<GtLine> = cli.gt.as_ref().map(|p| load_gt(Path::new(p))).unwrap_or_default();

    println!("\n{}", "-".repeat(72));
    println!("{:>4}  {:>6}  {:>5}  TEXT", "#", "CONF", "IoU");
    println!("{}", "-".repeat(72));
    for (i, p) in preds.iter().enumerate() {
        let best_iou = gts.iter().map(|g| p.bbox.iou(&g.bbox)).fold(0.0f32, f32::max);
        let iou_str = if gts.is_empty() { "  —  ".to_string() } else { format!("{:.3}", best_iou) };
        let flag = if p.confidence < 0.7 { "⚠" } else { " " };
        println!("{:>4}  {:.4}  {}  {} {}", i + 1, p.confidence, iou_str, flag, p.text);
    }
    println!("{}", "-".repeat(72));
    println!("  {} regions  |  {:.1} ms\n", preds.len(), ms);

    if !gts.is_empty() {
        let (tp, fp, fn_, cer_scores) = match_preds(&preds, &gts, cli.iou_thresh);
        let prec = if tp + fp > 0 { tp as f32 / (tp + fp) as f32 } else { 0.0 };
        let rec  = if tp + fn_ > 0 { tp as f32 / (tp + fn_) as f32 } else { 0.0 };
        let f1   = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
        let mean_cer = if cer_scores.is_empty() { 1.0 } else { cer_scores.iter().sum::<f32>() / cer_scores.len() as f32 };
        println!("  GT={}  Pred={}  F1={:.4}  Prec={:.4}  Rec={:.4}  CER={:.4}",
            gts.len(), preds.len(), f1, prec, rec, mean_cer);
    }

    if let Some(ref viz_path) = cli.viz {
        visualize(Path::new(image_path), &preds, &gts, cli.iou_thresh, Path::new(viz_path))?;
    }

    Ok(())
}

// ── Main ──────────────────────────────────────────────────────────────────────
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if let Some(ref path) = cli.single_image {
        run_single(path, &cli)
    } else {
        run_benchmark(&cli)
    }
}
