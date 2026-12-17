import type { CellStyle } from '../game/types'

export function drawCell(ctx: CanvasRenderingContext2D, x: number, y: number, radius: number, color: string, style: CellStyle, angle = 0, selected = false): void {
  ctx.save()
  ctx.translate(x, y)
  ctx.rotate(angle)
  ctx.fillStyle = color
  ctx.shadowColor = color
  ctx.shadowBlur = selected ? 18 : 8
  ctx.beginPath()
  if (style === 'orbit') {
    ctx.arc(0, 0, radius * 0.76, 0, Math.PI * 2)
    ctx.fill()
    ctx.lineWidth = Math.max(1, radius * 0.12)
    ctx.beginPath()
    ctx.ellipse(0, 0, radius * 1.2, radius * 0.54, 0.4, 0, Math.PI * 2)
    ctx.strokeStyle = `${color}b8`
    ctx.stroke()
  } else if (style === 'petal') {
    for (let i = 0; i < 6; i++) {
      ctx.save()
      ctx.rotate(i * Math.PI / 3)
      ctx.beginPath()
      ctx.ellipse(0, -radius * 0.68, radius * 0.35, radius * 0.65, 0, 0, Math.PI * 2)
      ctx.fill()
      ctx.restore()
    }
    ctx.beginPath()
    ctx.arc(0, 0, radius * 0.35, 0, Math.PI * 2)
    ctx.fill()
  } else {
    for (let i = 0; i < 8; i++) {
      const a = i * Math.PI / 4
      ctx.beginPath()
      ctx.arc(Math.cos(a) * radius * 0.72, Math.sin(a) * radius * 0.72, radius * 0.22, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.beginPath()
    ctx.arc(0, 0, radius * 0.4, 0, Math.PI * 2)
    ctx.fill()
  }
  if (selected) {
    ctx.shadowBlur = 0
    ctx.strokeStyle = '#f0e8c3'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.arc(0, 0, radius * 1.65, 0, Math.PI * 2)
    ctx.stroke()
  }
  ctx.restore()
}

export function cellSvg(style: CellStyle, color: string): string {
  const paths: Record<CellStyle, string> = {
    orbit: '<circle cx="32" cy="32" r="17"/><ellipse cx="32" cy="32" rx="27" ry="13" transform="rotate(-25 32 32)" fill="none" stroke-width="4"/>',
    petal: '<path d="M32 5C49 8 45 20 32 32 19 20 15 8 32 5zm27 27C56 49 44 45 32 32c12-13 24-17 27 0zm-27 27C15 56 19 44 32 32c13 12 17 24 0 27zM5 32C8 15 20 19 32 32 20 45 8 49 5 32z"/>',
    lattice: '<g fill="none" stroke-width="4">' + Array.from({ length: 8 }, (_, i) => `<circle cx="${32 + Math.cos(i * Math.PI / 4) * 23}" cy="${32 + Math.sin(i * Math.PI / 4) * 23}" r="7"/>`).join('') + '</g><circle cx="32" cy="32" r="10"/>',
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="${color}" stroke="${color}">${paths[style]}</svg>`
}
