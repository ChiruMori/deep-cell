/// <reference lib="webworker" />
import { trainNetworks } from '../game/network'
import type { Network, Sample } from '../game/types'

self.onmessage = (event: MessageEvent<{ models: Record<string, Network>; samples: Sample[] }>) => {
  try {
    self.postMessage({ models: trainNetworks(event.data.models, event.data.samples) })
  } catch {
    self.postMessage({ error: '训练失败' })
  }
}
