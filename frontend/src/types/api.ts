export type JsonValue =
  | string
  | number
  | boolean
  | null
  | JsonValue[]
  | { [key: string]: JsonValue };

export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number] | number[];
  bbox_xywhn: [number, number, number, number] | number[];
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  model_available: boolean;
  uptime_seconds: number;
}

export interface ModelMetadata {
  model_version: string | null;
  trained_at: string | null;
  dataset_version: string | null;
  split_seed: number | null;
  ultralytics_version: string | null;
  notes: string | string[] | null;
  metrics: Record<string, JsonValue> | null;
  per_source: Record<string, JsonValue> | null;
  per_country: Record<string, JsonValue> | null;
  experiment_id: string | null;
  architecture: string | null;
  base_checkpoint: string | null;
  base_checkpoint_sha256: string | null;
  checkpoint_sha256: string | null;
  dataset_manifest_sha256: string | null;
  image_size: number | null;
  confidence_threshold: number | null;
  gpu: string | null;
}

export interface ModelStatusResponse {
  available: boolean;
  model_path: string;
  model_name: string | null;
  device: string;
  class_names: string[];
  pothole_class_id: number | null;
  confidence_threshold: number;
  image_size: number;
  reason: string | null;
  metadata: ModelMetadata | null;
  loaded_at: string | null;
}

export interface ImageInferenceResponse {
  filename: string;
  original_filename: string;
  output_url: string;
  width: number;
  height: number;
  detections: Detection[];
  detection_count: number;
  confidence_threshold: number;
  image_size: number;
  processing_time_ms: number;
  model_name: string;
}

export type JobStatus = "queued" | "processing" | "completed" | "failed";

export interface VideoJobCreateResponse {
  job_id: string;
  status: JobStatus;
  message: string;
}

export interface VideoJobResponse {
  job_id: string;
  status: JobStatus;
  progress: number;
  message: string;
  original_filename: string;
  total_frames: number;
  processed_frames: number;
  frames_with_detections: number;
  total_detections: number;
  original_fps: number;
  processing_seconds: number;
  inference_fps: number;
  video_width: number;
  video_height: number;
  output_filename: string | null;
  output_url: string | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  confidence_threshold: number;
  image_size: number;
}

export interface ApiError {
  detail: string;
}
