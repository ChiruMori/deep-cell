import { LIMITS } from '../game/definitions'
import type { CellStyle, Effect } from '../game/types'

export function wrappedOffsets(position: number, radius: number, size: number): number[] { return [0, ...(position < radius ? [size] : []), ...(position > size - radius ? [-size] : [])] }

export function drawCell(ctx: CanvasRenderingContext2D, x: number, y: number, radius: number, color: string, style: CellStyle, angle = 0, selected = false, bound = false): void {
  ctx.save(); ctx.translate(x, y); ctx.rotate(angle); ctx.shadowColor = color; ctx.shadowBlur = selected ? 18 : 8
  ctx.fillStyle = color; ctx.beginPath();
  const polygonSides: Partial<Record<CellStyle, number>> = { pentagon: 5, hexagon: 6, heptagon: 7, octagon: 8 }
  const sides = polygonSides[style]
  if (sides) {
    for (let index = 0; index < sides; index++) { const point = index / sides * Math.PI * 2 - Math.PI / 2; const px = Math.cos(point) * radius; const py = Math.sin(point) * radius; if (!index) ctx.moveTo(px, py); else ctx.lineTo(px, py) }
    ctx.closePath()
  } else if (style === 'pathogen') {
    for (let index = 0; index < 10; index++) { const point = index / 10 * Math.PI * 2 - Math.PI / 2; const size = index % 2 ? radius * 0.68 : radius; const px = Math.cos(point) * size; const py = Math.sin(point) * size; if (!index) ctx.moveTo(px, py); else ctx.lineTo(px, py) }
    ctx.closePath()
  } else ctx.arc(0, 0, radius, 0, Math.PI * 2)
  ctx.fill(); ctx.shadowBlur = 0
  ctx.save(); ctx.beginPath(); ctx.arc(0, 0, radius * 0.86, 0, Math.PI * 2); ctx.clip(); ctx.strokeStyle = '#ffffffaa'; ctx.fillStyle = '#ffffff55'; ctx.lineWidth = Math.max(1, radius * 0.12)
  if (style === 'orbit') { ctx.beginPath(); ctx.ellipse(0, 0, radius * 0.9, radius * 0.38, 0.5, 0, Math.PI * 2); ctx.stroke(); ctx.beginPath(); ctx.arc(0, 0, radius * 0.22, 0, Math.PI * 2); ctx.fill() }
  else if (style === 'petal') for (let i = 0; i < 4; i++) { ctx.save(); ctx.rotate(i * Math.PI / 2); ctx.beginPath(); ctx.ellipse(0, -radius * 0.48, radius * 0.16, radius * 0.5, 0, 0, Math.PI * 2); ctx.fill(); ctx.restore() }
  else if (style === 'lattice') { for (let i = 0; i < 3; i++) { ctx.beginPath(); ctx.arc((i - 1) * radius * 0.35, 0, radius * 0.12, 0, Math.PI * 2); ctx.fill() }; ctx.beginPath(); ctx.moveTo(-radius, -radius * 0.35); ctx.lineTo(radius, radius * 0.35); ctx.stroke() }
  else if (style === 'crystal') { ctx.beginPath(); ctx.moveTo(0, -radius * 0.7); ctx.lineTo(radius * 0.55, 0); ctx.lineTo(0, radius * 0.7); ctx.lineTo(-radius * 0.55, 0); ctx.closePath(); ctx.stroke() }
  else if (style === 'spore') { for (let i = 0; i < 3; i++) { ctx.beginPath(); ctx.arc(Math.cos(i * 2.1) * radius * 0.42, Math.sin(i * 2.1) * radius * 0.42, radius * 0.16, 0, Math.PI * 2); ctx.fill() } }
  else if (style === 'pathogen') { for (let i = 0; i < 5; i++) { const point = i * Math.PI * 2 / 5; ctx.beginPath(); ctx.moveTo(Math.cos(point) * radius * 0.25, Math.sin(point) * radius * 0.25); ctx.lineTo(Math.cos(point) * radius * 0.82, Math.sin(point) * radius * 0.82); ctx.stroke() } }
  else if (sides) { for (let i = 0; i < sides; i++) { const point = i / sides * Math.PI * 2 - Math.PI / 2; ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(Math.cos(point) * radius * 0.72, Math.sin(point) * radius * 0.72); ctx.stroke() } }
  else { for (let i = 0; i < 4; i++) { ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(Math.cos(i * Math.PI / 2) * radius * 0.72, Math.sin(i * Math.PI / 2) * radius * 0.72); ctx.stroke() } }
  ctx.restore()
  if (selected || bound) { ctx.strokeStyle = bound ? '#f7f4e6' : '#f0e8c3'; ctx.lineWidth = bound ? Math.max(1.5, radius * 0.14) : 1; ctx.beginPath(); ctx.arc(0, 0, radius * (bound ? 1.3 : 1.5), 0, Math.PI * 2); ctx.stroke() }
  ctx.restore()
}

export function drawCargo(ctx: CanvasRenderingContext2D, x: number, y: number, radius = 2): void { ctx.fillStyle = '#e7c77e'; ctx.shadowColor = '#e7c77e'; ctx.shadowBlur = 5; ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0 }
export function drawAntibody(ctx: CanvasRenderingContext2D, x: number, y: number, radius = 2): void { ctx.fillStyle = '#f7f4e6'; ctx.shadowColor = '#f7f4e6'; ctx.shadowBlur = 6; ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0 }

export function cellSvg(style: CellStyle, color: string): string {
  const patterns: Record<CellStyle, string> = {
    orbit: '<circle cx="32" cy="32" r="25" fill="none" stroke="white" stroke-width="4"/><circle cx="32" cy="32" r="6" fill="white"/>',
    petal: '<circle cx="32" cy="12" r="6" fill="white"/><circle cx="52" cy="32" r="6" fill="white"/><circle cx="32" cy="52" r="6" fill="white"/><circle cx="12" cy="32" r="6" fill="white"/>',
    lattice: '<path d="M10 22h44M10 42h44M22 10v44M42 10v44" stroke="white" stroke-width="4"/>',
    crystal: '<path d="m32 10 18 22-18 22-18-22z" fill="none" stroke="white" stroke-width="4"/>',
    spore: '<circle cx="18" cy="23" r="6" fill="white"/><circle cx="46" cy="23" r="6" fill="white"/><circle cx="32" cy="45" r="8" fill="white"/>',
    star: '<path d="M32 8v48M8 32h48" stroke="white" stroke-width="4"/><circle cx="32" cy="32" r="6" fill="white"/>',
    pentagon: '<polygon points="32,7 56,25 47,54 17,54 8,25" fill="none" stroke="white" stroke-width="4"/>',
    hexagon: '<polygon points="32,7 54,20 54,44 32,57 10,44 10,20" fill="none" stroke="white" stroke-width="4"/>',
    heptagon: '<polygon points="32,7 54,17 58,39 43,56 21,56 6,39 10,17" fill="none" stroke="white" stroke-width="4"/>',
    octagon: '<polygon points="20,8 44,8 56,20 56,44 44,56 20,56 8,44 8,20" fill="none" stroke="white" stroke-width="4"/>',
    pathogen: '<path d="M32 7 39 19 53 14 50 29 59 38 45 43 44 58 32 49 20 58 19 43 5 38 14 29 11 14 25 19z" fill="none" stroke="white" stroke-width="4"/>',
  }
  const polygonPoints = (sides: number, innerRadius = 29) => Array.from({ length: sides }, (_, index) => {
    const angle = index / sides * Math.PI * 2 - Math.PI / 2
    return `${(32 + Math.cos(angle) * innerRadius).toFixed(1)},${(32 + Math.sin(angle) * innerRadius).toFixed(1)}`
  }).join(' ')
  const polygonSides: Partial<Record<CellStyle, number>> = { pentagon: 5, hexagon: 6, heptagon: 7, octagon: 8 }
  const sides = polygonSides[style]
  const outer = style === 'pathogen'
    ? `<polygon points="${Array.from({ length: 10 }, (_, index) => { const angle = index / 10 * Math.PI * 2 - Math.PI / 2; const size = index % 2 ? 20 : 29; return `${(32 + Math.cos(angle) * size).toFixed(1)},${(32 + Math.sin(angle) * size).toFixed(1)}` }).join(' ')}" fill="${color}"/>`
    : sides
      ? `<polygon points="${polygonPoints(sides)}" fill="${color}"/>`
      : `<circle cx="32" cy="32" r="29" fill="${color}"/>`
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">${outer}${patterns[style]}</svg>`
}


export function drawDash(ctx: CanvasRenderingContext2D, x: number, y: number, radius: number, color: string, angle: number) {
  ctx.save()
  ctx.translate(x, y)
  ctx.rotate(angle)
  ctx.strokeStyle = color
  ctx.lineWidth = 1.6
  ctx.lineCap = 'round'
  for (const lane of [-1, 0, 1]) {
    ctx.globalAlpha = lane === 0 ? 0.7 : 0.4
    ctx.beginPath()
    ctx.moveTo(-radius, lane * radius * 0.45)
    ctx.lineTo(-radius * (lane === 0 ? 3.2 : 2.2), lane * radius * 0.45)
    ctx.stroke()
  }
  ctx.restore()
}

export function drawEffect(ctx: CanvasRenderingContext2D, effect: Effect, now: number): void {
  const progress = Math.max(0, (now - effect.time) / LIMITS.effectDuration)
  if (progress >= 1) return
  ctx.save()
  ctx.globalAlpha = 1 - progress
  if (effect.kind === 'strike') {
    const radius = effect.radius * (1.3 + progress)
    ctx.strokeStyle = '#ff997d'
    ctx.lineWidth = 2.5 * (1 - progress)
    for (const x of wrappedOffsets(effect.x, radius, LIMITS.width)) {
      for (const y of wrappedOffsets(effect.y, radius, LIMITS.height)) {
        ctx.beginPath()
        ctx.arc(effect.x + x, effect.y + y, radius, 0, Math.PI * 2)
        ctx.stroke()
      }
    }
  } else if (effect.kind === 'death') {
    const radius = effect.radius * (1 + 1.6 * (1 - (1 - progress) ** 2))
    for (const x of wrappedOffsets(effect.x, radius * 1.35, LIMITS.width)) {
      for (const y of wrappedOffsets(effect.y, radius * 1.35, LIMITS.height)) {
        drawCell(ctx, effect.x + x, effect.y + y, radius, effect.color, effect.style, effect.angle)
        ctx.beginPath()
        ctx.arc(effect.x + x, effect.y + y, radius * 1.28, 0, Math.PI * 2)
        ctx.strokeStyle = '#fff4d1'
        ctx.lineWidth = 1.6
        ctx.stroke()
      }
    }
  } else {
    // 环面边界处只绘制最短路径的两段，不横穿整个画布。
    for (const x of wrappedOffsets(effect.x, Math.abs(effect.dx) + 4, LIMITS.width)) {
      for (const y of wrappedOffsets(effect.y, Math.abs(effect.dy) + 4, LIMITS.height)) {
        const fromX = effect.x + x, fromY = effect.y + y
        ctx.beginPath()
        ctx.moveTo(fromX, fromY)
        ctx.lineTo(fromX + effect.dx, fromY + effect.dy)
        ctx.strokeStyle = '#e7c77e88'
        ctx.lineWidth = 1.2
        ctx.stroke()
        drawCargo(ctx, fromX + progress * effect.dx, fromY + progress * effect.dy, 3)
      }
    }
  }
  ctx.restore()
}
