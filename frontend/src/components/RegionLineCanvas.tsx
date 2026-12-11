import { useMemo, useRef, useState } from 'react'
import type { AlgorithmPlanLine, AlgorithmPlanRegion } from '../api/backend'

interface PreviewBox {
  bbox_xywhn: [number, number, number, number]
  class_name: string
  confidence?: number
}

interface RegionLineCanvasProps {
  imageSrc?: string | null
  regions: AlgorithmPlanRegion[]
  lines: AlgorithmPlanLine[]
  previewBoxes?: PreviewBox[]
  onChangeRegions: (regions: AlgorithmPlanRegion[]) => void
  onChangeLines: (lines: AlgorithmPlanLine[]) => void
}

type DrawMode = 'view' | 'polygon' | 'line'

const REGION_COLORS = ['#0a72ef', '#10b981', '#f59e0b', '#8b5cf6', '#ef4444']

function computeBboxFromPoints(points: Array<[number, number]>): [number, number, number, number] {
  const xs = points.map((p) => p[0])
  const ys = points.map((p) => p[1])
  const minX = Math.min(...xs)
  const maxX = Math.max(...xs)
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys)
  return [
    Number(((minX + maxX) / 2).toFixed(4)),
    Number(((minY + maxY) / 2).toFixed(4)),
    Number(Math.max(maxX - minX, 0.01).toFixed(4)),
    Number(Math.max(maxY - minY, 0.01).toFixed(4)),
  ]
}

export default function RegionLineCanvas({
  imageSrc,
  regions,
  lines,
  previewBoxes = [],
  onChangeRegions,
  onChangeLines,
}: RegionLineCanvasProps) {
  const [mode, setMode] = useState<DrawMode>('view')
  const [draftPoints, setDraftPoints] = useState<Array<[number, number]>>([])
  const [newName, setNewName] = useState('')
  const svgRef = useRef<SVGSVGElement>(null)

  const handleCanvasClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (mode === 'view') return
    const rect = svgRef.current?.getBoundingClientRect()
    if (!rect || rect.width <= 0 || rect.height <= 0) return
    const nx = Number(Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)).toFixed(4))
    const ny = Number(Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height)).toFixed(4))

    if (mode === 'line') {
      const next: Array<[number, number]> = [...draftPoints, [nx, ny]]
      if (next.length >= 2) {
        const lineIndex = lines.length + 1
        const newLine: AlgorithmPlanLine = {
          line_id: `line_${Date.now().toString(36).slice(-4)}_${lineIndex}`,
          name: newName.trim() || `虚拟拌线 ${lineIndex}`,
          points: [next[0], next[1]],
        }
        onChangeLines([...lines, newLine])
        setDraftPoints([])
        setNewName('')
        setMode('view')
      } else {
        setDraftPoints(next)
      }
      return
    }

    if (mode === 'polygon') {
      setDraftPoints((prev) => [...prev, [nx, ny]])
    }
  }

  const finishPolygon = () => {
    if (draftPoints.length < 3) return
    const idx = regions.length + 1
    const region: AlgorithmPlanRegion = {
      region_id: `zone_${Date.now().toString(36).slice(-4)}_${idx}`,
      name: newName.trim() || `自定义区域 ${idx}`,
      source: 'user_polygon',
      required: true,
      shape: 'polygon',
      points: draftPoints,
      bbox_xywhn: computeBboxFromPoints(draftPoints),
    }
    onChangeRegions([...regions, region])
    setDraftPoints([])
    setNewName('')
    setMode('view')
  }

  const cancelDrawing = () => {
    setDraftPoints([])
    setMode('view')
  }

  const removeRegion = (regionId: string) => {
    onChangeRegions(regions.filter((r) => r.region_id !== regionId))
  }

  const removeLine = (lineId: string) => {
    onChangeLines(lines.filter((l) => l.line_id !== lineId))
  }

  const draftPolylinePoints = useMemo(
    () => draftPoints.map((p) => `${p[0] * 1000},${p[1] * 600}`).join(' '),
    [draftPoints]
  )

  return (
    <div style={{ padding: 16, borderRadius: 10, background: '#fff', boxShadow: 'var(--shadow-ring)' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap', marginBottom: 12 }}>
        <div>
          <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--gray-900)' }}>
            区域（多边形 ROI）与虚拟拌线画布
          </div>
          <div style={{ fontSize: 11, color: 'var(--gray-500)', marginTop: 2 }}>
            在样图上直接点击画出发油台/仓位多边形区域或警戒拌线，保存后实时编译进规则引擎。
          </div>
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
          {mode !== 'view' && (
            <input
              type="text"
              className="input"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder={mode === 'polygon' ? '输入区域名（如 1号仓位）' : '输入拌线名（如 入口拌线）'}
              style={{ width: 170, padding: '5px 8px', fontSize: 12 }}
            />
          )}
          <button
            className={mode === 'polygon' ? 'btn btn-primary' : 'btn btn-secondary'}
            onClick={() => {
              setDraftPoints([])
              setMode(mode === 'polygon' ? 'view' : 'polygon')
            }}
            style={{ padding: '6px 12px', fontSize: 12 }}
          >
            {mode === 'polygon' ? '正在画多边形...' : '+ 绘制多边形区域'}
          </button>
          <button
            className={mode === 'line' ? 'btn btn-primary' : 'btn btn-secondary'}
            onClick={() => {
              setDraftPoints([])
              setMode(mode === 'line' ? 'view' : 'line')
            }}
            style={{ padding: '6px 12px', fontSize: 12 }}
          >
            {mode === 'line' ? '请点起点和终点...' : '+ 绘制虚拟拌线'}
          </button>
          {mode === 'polygon' && draftPoints.length >= 3 && (
            <button
              className="btn btn-primary"
              onClick={finishPolygon}
              style={{ padding: '6px 12px', fontSize: 12, background: '#10b981', borderColor: '#10b981' }}
            >
              完成闭合 ({draftPoints.length} 点)
            </button>
          )}
          {mode !== 'view' && (
            <button className="btn btn-secondary" onClick={cancelDrawing} style={{ padding: '6px 10px', fontSize: 12 }}>
              取消
            </button>
          )}
        </div>
      </div>

      {mode !== 'view' && (
        <div style={{ marginBottom: 10, padding: '7px 10px', borderRadius: 6, background: 'rgba(10,114,239,0.06)', fontSize: 12, color: '#0a72ef' }}>
          {mode === 'polygon'
            ? `提示：在下方画布依次点击多边形顶点（已点 ${draftPoints.length} 个点，至少 3 个点后点击「完成闭合」或双击闭合）。`
            : `提示：在下方画布点击 2 个点确定虚拟拌线的起点和终点（已点 ${draftPoints.length}/2 个点）。`}
        </div>
      )}

      <div
        style={{
          position: 'relative',
          width: '100%',
          aspectRatio: '16 / 9',
          maxHeight: 380,
          borderRadius: 8,
          overflow: 'hidden',
          border: '1px solid var(--gray-200)',
          background: imageSrc
            ? '#0f172a'
            : 'linear-gradient(135deg, #f8fafc 0%, #eef2f7 100%)',
          userSelect: 'none',
        }}
      >
        {imageSrc ? (
          <img
            src={imageSrc}
            alt="样图画布"
            style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block', pointerEvents: 'none' }}
          />
        ) : (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--gray-400)',
              fontSize: 12,
              pointerEvents: 'none',
            }}
          >
            归一化坐标系画布 (0~100%) — 点击上方按钮可直接绘制多边形区域或虚拟拌线
          </div>
        )}

        <svg
          ref={svgRef}
          viewBox="0 0 1000 600"
          preserveAspectRatio="none"
          onClick={handleCanvasClick}
          onDoubleClick={() => {
            if (mode === 'polygon' && draftPoints.length >= 3) finishPolygon()
          }}
          style={{
            position: 'absolute',
            inset: 0,
            width: '100%',
            height: '100%',
            cursor: mode === 'view' ? 'default' : 'crosshair',
          }}
        >
          {/* 轻网格线（无底图时辅助对齐） */}
          {!imageSrc && (
            <g stroke="#cbd5e1" strokeWidth="1" strokeDasharray="4 4" opacity="0.55">
              <line x1="250" y1="0" x2="250" y2="600" />
              <line x1="500" y1="0" x2="500" y2="600" />
              <line x1="750" y1="0" x2="750" y2="600" />
              <line x1="0" y1="150" x2="1000" y2="150" />
              <line x1="0" y1="300" x2="1000" y2="300" />
              <line x1="0" y1="450" x2="1000" y2="450" />
            </g>
          )}

          {/* 已有 ROI 区域（多边形或矩形） */}
          {regions.map((region, idx) => {
            const color = REGION_COLORS[idx % REGION_COLORS.length]
            if (region.points && region.points.length >= 3) {
              const pts = region.points.map((p) => `${p[0] * 1000},${p[1] * 600}`).join(' ')
              const labelX = region.points[0][0] * 1000
              const labelY = Math.max(22, region.points[0][1] * 600 - 8)
              return (
                <g key={region.region_id}>
                  <polygon points={pts} fill={`${color}26`} stroke={color} strokeWidth="3" />
                  <text x={labelX} y={labelY} fill={color} fontSize="18" fontWeight="700">
                    {region.name || region.region_id}
                  </text>
                </g>
              )
            }
            if (region.bbox_xywhn && region.bbox_xywhn.length >= 4) {
              const [cx, cy, w, h] = region.bbox_xywhn
              const x = (cx - w / 2) * 1000
              const y = (cy - h / 2) * 600
              return (
                <g key={region.region_id}>
                  <rect x={x} y={y} width={w * 1000} height={h * 600} fill={`${color}20`} stroke={color} strokeWidth="3" />
                  <text x={x + 6} y={Math.max(22, y + 20)} fill={color} fontSize="18" fontWeight="700">
                    {region.name || region.region_id}
                  </text>
                </g>
              )
            }
            return null
          })}

          {/* 已有虚拟拌线 */}
          {lines.map((line) => {
            const [p1, p2] = line.points
            const x1 = p1[0] * 1000
            const y1 = p1[1] * 600
            const x2 = p2[0] * 1000
            const y2 = p2[1] * 600
            return (
              <g key={line.line_id}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#ef4444" strokeWidth="4" strokeDasharray="10 6" />
                <circle cx={x1} cy={y1} r="7" fill="#ef4444" />
                <circle cx={x2} cy={y2} r="7" fill="#ef4444" />
                <text x={(x1 + x2) / 2} y={Math.max(22, (y1 + y2) / 2 - 10)} fill="#dc2626" fontSize="18" fontWeight="700">
                  {line.name || line.line_id}
                </text>
              </g>
            )
          })}

          {/* 试打标 / 沙箱检测框叠加 */}
          {previewBoxes.map((box, idx) => {
            const [cx, cy, w, h] = box.bbox_xywhn
            const x = (cx - w / 2) * 1000
            const y = (cy - h / 2) * 600
            return (
              <g key={`det-${idx}`}>
                <rect x={x} y={y} width={w * 1000} height={h * 600} fill="none" stroke="#16a34a" strokeWidth="2.5" />
                <text x={x + 4} y={Math.max(18, y - 4)} fill="#15803d" fontSize="15" fontWeight="700">
                  {box.class_name}{box.confidence != null ? ` ${(box.confidence * 100).toFixed(0)}%` : ''}
                </text>
              </g>
            )
          })}

          {/* 绘制中的草稿点与连线 */}
          {draftPoints.length > 0 && (
            <g>
              {draftPoints.length >= 2 && (
                <polyline
                  points={draftPolylinePoints}
                  fill={mode === 'polygon' ? 'rgba(10,114,239,0.16)' : 'none'}
                  stroke="#0a72ef"
                  strokeWidth="3"
                  strokeDasharray="6 4"
                />
              )}
              {draftPoints.map((p, idx) => (
                <circle key={idx} cx={p[0] * 1000} cy={p[1] * 600} r="7" fill="#0a72ef" stroke="#fff" strokeWidth="2" />
              ))}
            </g>
          )}
        </svg>
      </div>

      {/* 区域与拌线标签列表 */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 12 }}>
        {regions.map((r, idx) => (
          <span
            key={r.region_id}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '4px 10px',
              borderRadius: 999,
              fontSize: 12,
              background: 'var(--gray-50)',
              border: `1px solid ${REGION_COLORS[idx % REGION_COLORS.length]}55`,
              color: 'var(--gray-800)',
            }}
          >
            <span style={{ width: 8, height: 8, borderRadius: '50%', background: REGION_COLORS[idx % REGION_COLORS.length] }} />
            <strong>{r.name || r.region_id}</strong>
            <span style={{ color: 'var(--gray-400)', fontSize: 11 }}>
              {r.points && r.points.length >= 3 ? `多边形(${r.points.length}点)` : r.bbox_xywhn ? '矩形' : '待框选'}
            </span>
            <button
              onClick={() => removeRegion(r.region_id)}
              style={{ border: 'none', background: 'transparent', color: 'var(--gray-400)', cursor: 'pointer', padding: 0, fontSize: 13 }}
              title="删除区域"
            >
              ×
            </button>
          </span>
        ))}
        {lines.map((l) => (
          <span
            key={l.line_id}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '4px 10px',
              borderRadius: 999,
              fontSize: 12,
              background: 'rgba(239,68,68,0.06)',
              border: '1px solid rgba(239,68,68,0.35)',
              color: '#b91c1c',
            }}
          >
            <span>━</span>
            <strong>{l.name || l.line_id}</strong>
            <span style={{ fontSize: 11, opacity: 0.8 }}>拌线</span>
            <button
              onClick={() => removeLine(l.line_id)}
              style={{ border: 'none', background: 'transparent', color: '#dc2626', cursor: 'pointer', padding: 0, fontSize: 13 }}
              title="删除拌线"
            >
              ×
            </button>
          </span>
        ))}
        {regions.length === 0 && lines.length === 0 && (
          <span style={{ fontSize: 12, color: 'var(--gray-400)' }}>暂未划定区域或拌线（默认作用于全画面）</span>
        )}
      </div>
    </div>
  )
}
