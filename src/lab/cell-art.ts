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
  } else if (style === 'lattice') {
    for (let i = 0; i < 8; i++) {
      const a = i * Math.PI / 4
      ctx.beginPath()
      ctx.arc(Math.cos(a) * radius * 0.72, Math.sin(a) * radius * 0.72, radius * 0.22, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.beginPath()
    ctx.arc(0, 0, radius * 0.4, 0, Math.PI * 2)
    ctx.fill()
  } else if (style === 'crystal') {
    polygon(ctx, radius, 6, Math.PI / 6)
    ctx.fill()
    ctx.strokeStyle = '#ffffffbb'
    ctx.lineWidth = Math.max(1, radius * 0.1)
    ctx.stroke()
    polygon(ctx, radius * 0.48, 4, Math.PI / 4)
    ctx.fillStyle = '#ffffff88'
    ctx.fill()
  } else if (style === 'spore') {
    for (let i = 0; i < 5; i++) {
      const a = i * Math.PI * 2 / 5
      ctx.beginPath()
      ctx.arc(Math.cos(a) * radius * 0.7, Math.sin(a) * radius * 0.7, radius * 0.25, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.beginPath()
    ctx.arc(0, 0, radius * 0.48, 0, Math.PI * 2)
    ctx.fill()
  } else {
    polygon(ctx, radius, 10, -Math.PI / 2, 0.48)
    ctx.fill()
    ctx.beginPath()
    ctx.arc(0, 0, radius * 0.18, 0, Math.PI * 2)
    ctx.fillStyle = '#ffffffcc'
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

function polygon(ctx: CanvasRenderingContext2D, radius: number, points: number, rotation: number, innerScale = 1): void {
  ctx.beginPath()
  for (let index = 0; index < points; index++) {
    const scale = index % 2 === 0 ? 1 : innerScale
    const angle = rotation + index * Math.PI * 2 / points
    const x = Math.cos(angle) * radius * scale
    const y = Math.sin(angle) * radius * scale
    if (index === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  }
  ctx.closePath()
}

export function cellSvg(style: CellStyle, color: string): string {
  const paths: Record<CellStyle, string> = {
    orbit: '<circle cx="32" cy="32" r="17"/><ellipse cx="32" cy="32" rx="27" ry="13" transform="rotate(-25 32 32)" fill="none" stroke-width="4"/>',
    petal: '<path d="M32 5C49 8 45 20 32 32 19 20 15 8 32 5zm27 27C56 49 44 45 32 32c12-13 24-17 27 0zm-27 27C15 56 19 44 32 32c13 12 17 24 0 27zM5 32C8 15 20 19 32 32 20 45 8 49 5 32z"/>',
    lattice: '<g fill="none" stroke-width="4">' + Array.from({ length: 8 }, (_, i) => `<circle cx="${32 + Math.cos(i * Math.PI / 4) * 23}" cy="${32 + Math.sin(i * Math.PI / 4) * 23}" r="7"/>`).join('') + '</g><circle cx="32" cy="32" r="10"/>',
    crystal: '<path d="m32 3 25 14v29L32 61 7 46V17z"/><path d="m32 16 14 16-14 16-14-16z" fill="white" fill-opacity=".55"/>',
    spore: '<g><circle cx="32" cy="12" r="8"/><circle cx="51" cy="26" r="8"/><circle cx="44" cy="48" r="8"/><circle cx="20" cy="48" r="8"/><circle cx="13" cy="26" r="8"/><circle cx="32" cy="32" r="13"/></g>',
    star: '<path d="m32 3 6 18 17-11-9 18 17 4-18 6 11 17-18-9-6 17-6-18-17 11 9-18-17-4 18-6L8 11l18 9z"/><circle cx="32" cy="32" r="5" fill="white"/>',
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="${color}" stroke="${color}">${paths[style]}</svg>`
}
