import { useEffect, useRef } from 'react'
import { LIMITS, PATHOGEN } from '../game/definitions'
import { distance } from '../game/mechanics'
import type { Cell, World } from '../game/types'
import { drawAntibody, drawCell, drawCargo, drawDash, drawEffect, wrappedOffsets } from './cell-art'

interface Props { world: World | null; revision: number; selected: number | null; onSelect: (cell: Cell) => void }

export function WorldCanvas({ world, revision, selected, onSelect }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const element = canvas.current; const context = element?.getContext('2d'); if (!element || !context) return
    const ratio = window.devicePixelRatio || 1; const { width, height } = element.getBoundingClientRect(); element.width = width * ratio; element.height = height * ratio
    context.setTransform(element.width / LIMITS.width, 0, 0, element.height / LIMITS.height, 0, 0); context.fillStyle = '#101a23'; context.fillRect(0, 0, LIMITS.width, LIMITS.height)
    context.strokeStyle = 'rgba(164,204,185,.045)'; context.lineWidth = 1
    for (let x = 0; x < LIMITS.width; x += 36) { context.beginPath(); context.moveTo(x, 0); context.lineTo(x, LIMITS.height); context.stroke() }
    for (let y = 0; y < LIMITS.height; y += 36) { context.beginPath(); context.moveTo(0, y); context.lineTo(LIMITS.width, y); context.stroke() }
    if (!world) return
    const zone = context.createRadialGradient(world.safeZone.x, world.safeZone.y, 10, world.safeZone.x, world.safeZone.y, world.safeZone.radius); zone.addColorStop(0, 'rgba(118,198,152,.11)'); zone.addColorStop(1, 'rgba(118,198,152,0)'); context.fillStyle = zone; context.beginPath(); context.arc(world.safeZone.x, world.safeZone.y, world.safeZone.radius, 0, Math.PI * 2); context.fill()
    context.strokeStyle = 'rgba(160,218,169,.23)'; context.setLineDash([5, 9]); context.beginPath(); context.arc(world.safeZone.x, world.safeZone.y, world.safeZone.radius, 0, Math.PI * 2); context.stroke(); context.setLineDash([])
    for (const antibody of world.antibodies) drawAntibody(context, antibody.x, antibody.y, LIMITS.antibodyRadius)
    for (const cell of world.cells) {
      const definition = cell.infected ? world.infectedDefinition : cell.typeId === PATHOGEN.id ? world.pathogenDefinition : world.definitions.find(d => d.id === cell.typeId); if (!definition) continue
      const angle = Math.atan2(cell.vy, cell.vx)
      const dashing = cell.dashTrial?.used
      const extent = definition.radius * (dashing ? 3.2 : 1)
      const horizontalCopies = wrappedOffsets(cell.x, extent, LIMITS.width)
      const verticalCopies = wrappedOffsets(cell.y, extent, LIMITS.height)
      for (const offsetX of horizontalCopies) for (const offsetY of verticalCopies) {
        if (dashing) drawDash(context, cell.x + offsetX, cell.y + offsetY, definition.radius, definition.color, angle)
        drawCell(context, cell.x + offsetX, cell.y + offsetY, definition.radius, definition.color, definition.style, angle, cell.id === selected, cell.antibodyBound > 0)
        if (cell.cargo > 0) drawCargo(context, cell.x + offsetX, cell.y + offsetY, 2 + cell.cargo / LIMITS.cargoCapacity * 2)
      }
      if (cell.id === selected) drawSenseRays(context, cell, definition.radius, definition.vision, definition.visionDirections)
    }
    for (const effect of world.effects) drawEffect(context, effect, world.time)
  }, [world, revision, selected])

  function selectAt(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!world) return
    const rect = event.currentTarget.getBoundingClientRect(); const point = { x: (event.clientX - rect.left) / rect.width * LIMITS.width, y: (event.clientY - rect.top) / rect.height * LIMITS.height }
    const cell = [...world.cells].reverse().find(candidate => { const definition = candidate.infected ? world.infectedDefinition : candidate.typeId === PATHOGEN.id ? world.pathogenDefinition : world.definitions.find(d => d.id === candidate.typeId); return definition && distance(candidate, point) < definition.radius * 1.8 })
    if (cell) onSelect(cell)
  }
  return <canvas ref={canvas} className="world-canvas" onPointerDown={selectAt} role="img" aria-label="细胞实验画布，点击细胞查看详情" />
}

function drawSenseRays(context: CanvasRenderingContext2D, cell: Cell, radius: number, vision: number, directions: number): void {
  const heading = Math.atan2(cell.vy, cell.vx); context.save(); context.translate(cell.x, cell.y); context.strokeStyle = 'rgba(240,232,195,.5)'; context.lineWidth = 0.8; context.setLineDash([3, 4])
  for (let index = 0; index < directions; index++) { const angle = heading + index / directions * Math.PI * 2; context.beginPath(); context.moveTo(Math.cos(angle) * radius * 1.2, Math.sin(angle) * radius * 1.2); context.lineTo(Math.cos(angle) * vision, Math.sin(angle) * vision); context.stroke() }
  context.restore()
}
