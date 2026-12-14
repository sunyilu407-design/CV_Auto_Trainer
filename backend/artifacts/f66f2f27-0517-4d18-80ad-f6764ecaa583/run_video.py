import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from runtime_support import RuntimeSession

CONFIG_PATH = Path(__file__).with_name('pipeline.json')

def _find_default_weights(pipeline: dict) -> str:
    base_dir = Path(__file__).resolve().parent
    for step in pipeline.get('model_pipeline', []):
        rel = step.get('bundle_weight_path')
        if rel and (base_dir / rel).exists():
            return str(base_dir / rel)
    for cand in sorted(base_dir.glob('models/**/best.pt')):
        return str(cand)
    direct = base_dir / 'best.pt'
    if direct.exists():
        return str(direct)
    return pipeline.get('training_recommendation', {}).get('recommended_model', 'yolo11s.pt')

def _draw_overlays(frame, pipeline: dict, events: list):
    h, w = frame.shape[:2]
    for idx, region in enumerate(pipeline.get('regions', []) or []):
        color = [(239, 114, 10), (16, 185, 129), (11, 158, 245), (246, 92, 139)][idx % 4]
        name = str(region.get('name') or region.get('region_id') or 'ROI')
        points = region.get('points')
        if isinstance(points, list) and len(points) >= 3:
            pts = np.array([[int(float(p[0]) * w), int(float(p[1]) * h)] for p in points], dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(frame, name, (int(pts[0][0]), max(int(pts[0][1]) - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        elif region.get('bbox_xywhn') and len(region['bbox_xywhn']) >= 4:
            cx, cy, rw, rh = [float(v) for v in region['bbox_xywhn'][:4]]
            x1, y1 = int((cx - rw / 2) * w), int((cy - rh / 2) * h)
            x2, y2 = int((cx + rw / 2) * w), int((cy + rh / 2) * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, name, (x1 + 4, max(y1 + 18, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    for line in pipeline.get('lines', []) or []:
        pts = line.get('points')
        if isinstance(pts, list) and len(pts) >= 2:
            p1 = (int(float(pts[0][0]) * w), int(float(pts[0][1]) * h))
            p2 = (int(float(pts[1][0]) * w), int(float(pts[1][1]) * h))
            cv2.line(frame, p1, p2, (0, 0, 255), 3)
    if events:
        banner_h = min(28 * len(events) + 12, max(60, h // 4))
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (24, 24, 185), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        for i, ev in enumerate(events[:4]):
            txt = f"ALERT: {ev.get('event_code')} ({ev.get('class_name') or '-' })"
            cv2.putText(frame, txt, (12, 22 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def main():
    parser = argparse.ArgumentParser(description='End-to-end video inference + rule engine runner')
    parser.add_argument('--source', required=True, help='video path, RTSP url, or webcam index (e.g. 0)')
    parser.add_argument('--weights', default='', help='path to best.pt (auto-detected if omitted)')
    parser.add_argument('--output', default='', help='optional annotated output video path (.mp4)')
    parser.add_argument('--events-out', default='events.json', help='output JSON path for triggered rule events')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--frame-step', type=int, default=1, help='process every N-th frame')
    parser.add_argument('--show', action='store_true', help='display live preview window')
    args = parser.parse_args()

    pipeline = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    weights_path = args.weights or _find_default_weights(pipeline)
    print(f'Loading YOLO weights: {weights_path}')
    model = YOLO(weights_path)
    session = RuntimeSession(pipeline)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video source: {args.source}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps / max(1, args.frame_step), (width, height))

    all_events = []
    frame_idx = 0
    processed = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if args.frame_step > 1 and (frame_idx - 1) % args.frame_step != 0:
                continue
            processed += 1
            ts_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC) or ((frame_idx / fps) * 1000))
            h, w = frame.shape[:2]
            detections = []
            preds = model.predict(source=frame, conf=args.conf, iou=args.iou, verbose=False)
            for r in preds:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf_val = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    label = model.names.get(cls_id, f'class_{cls_id}') if isinstance(model.names, dict) else str(cls_id)
                    detections.append({
                        'class_name': label,
                        'confidence': round(conf_val, 4),
                        'bbox_xywhn': [round(((x1 + x2) / 2.0) / w, 4), round(((y1 + y2) / 2.0) / h, 4), round(max(x2 - x1, 1) / w, 4), round(max(y2 - y1, 1) / h, 4)],
                    })
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    cv2.putText(frame, f'{label} {conf_val:.2f}', (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)
            res = session.process_frame({'frame_index': processed, 'timestamp_ms': ts_ms, 'detections': detections})
            frame_events = res.get('events', [])
            if frame_events:
                all_events.extend(frame_events)
                for ev in frame_events:
                    print(f'[ALERT {ts_ms/1000:.1f}s] {ev.get("event_code")} -> {ev.get("payload")}')
            _draw_overlays(frame, pipeline, frame_events)
            if writer is not None:
                writer.write(frame)
            if args.show:
                cv2.imshow('CV Auto Trainer Runtime', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    Path(args.events_out).write_text(json.dumps({'frame_count': processed, 'events': all_events}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Done: processed {processed} frames, triggered {len(all_events)} events -> {args.events_out}')

if __name__ == '__main__':
    main()
