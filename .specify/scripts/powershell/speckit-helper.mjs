import { readFile, writeFile } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import { parse } from 'yaml'

const strategies = new Set(['replace', 'prepend', 'append', 'wrap', 'replace-section'])
const templateTypes = new Set(['template', 'command', 'script'])

export function validateSelector(strategy, selector, present) {
  if (strategy !== 'replace-section') {
    if (present) throw new Error("selector is only valid with strategy 'replace-section'")
    return
  }
  if (typeof selector !== 'string' || !selector || selector !== selector.toLowerCase()
    || !/^[\p{L}\p{N}_-]+$/u.test(selector)) {
    throw new Error('replace-section selector must be a non-empty lowercase anchor (letters, numbers, hyphens, underscores; no leading #)')
  }
}

export function readPresetTemplate(yamlText, templateName) {
  const data = parse(yamlText)
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('manifest root must be a mapping')
  const templates = data.provides?.templates
  if (!Array.isArray(templates) || templates.length === 0) throw new Error('manifest must provide at least one template')
  for (const template of templates) {
    if (!template || typeof template !== 'object' || Array.isArray(template)) throw new Error('manifest template entries must be mappings')
    for (const field of ['type', 'name', 'file']) {
      if (typeof template[field] !== 'string') throw new Error(`manifest template ${field} must be a string`)
    }
    if (!templateTypes.has(template.type)) throw new Error('invalid manifest template type')
    const strategyValue = template.strategy ?? 'replace'
    if (typeof strategyValue !== 'string') throw new Error('manifest template strategy must be a string')
    const strategy = strategyValue.toLowerCase()
    if (!strategies.has(strategy)) throw new Error('invalid manifest template strategy')
    if (template.type === 'script' && !['replace', 'wrap'].includes(strategy)) throw new Error('invalid manifest script strategy')
    validateSelector(strategy, template.selector, Object.hasOwn(template, 'selector'))
  }
  const match = templates.find(template => template.name === templateName && template.type === 'template')
  if (!match) return { found: false, strategy: 'replace', file: '', selector: '' }
  return { found: true, strategy: (match.strategy ?? 'replace').toLowerCase(), file: match.file, selector: match.selector ?? '' }
}

function markdownAnchor(title) {
  let text = title.replace(/`+([^`]*?)`+/g, '$1').replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
  text = text.replace(/(\*{1,2}|~~)(.*?)\1/g, '$2')
  while (true) {
    const next = text.replace(/(?<!\w)(_+)(.*?)(?<!_)\1(?!\w)/g, '$2')
    if (next === text) break
    text = next
  }
  return [...text.toLowerCase()].filter(char => /[\p{L}\p{N} _-]/u.test(char)).join('').replaceAll(' ', '-')
}

// 逐行扫描标题，仅收集正文中的 ATX 标题，跳过 YAML 头、代码围栏和 HTML 注释。
function scanMarkdownHeadings(content) {
  const lines = [...content.matchAll(/[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+/g)]
  const headings = []
  let offset = content.startsWith('\uFEFF') ? 1 : 0
  let inFrontmatter = /^---[ \t]*(?:\r\n|\r|\n)/.test(content.slice(offset))
  let fence = ''
  let fenceLength = 0
  let inComment = false
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index][0]
    const start = offset
    offset += line.length
    const text = line.replace(/[\r\n]+$/, '')
    if (inFrontmatter) {
      if (index > 0 && /^---[ \t]*$/.test(text)) inFrontmatter = false
      continue
    }
    if (fence) {
      const closing = text.match(/^ {0,3}(`+|~+)[ \t]*$/)
      if (closing && closing[1][0] === fence && closing[1].length >= fenceLength) fence = ''
      continue
    }
    if (inComment || /^ {0,3}<!--/.test(text)) {
      inComment = !text.includes('-->')
      continue
    }
    const opening = text.match(/^ {0,3}(`{3,}|~{3,})(.*)$/)
    if (opening && !(opening[1][0] === '`' && opening[2].includes('`'))) {
      fence = opening[1][0]
      fenceLength = opening[1].length
      continue
    }
    const heading = text.match(/^ {0,3}(#{1,6})(?:[ \t]+(.*?)|)[ \t]*$/)
    if (!heading) continue
    const title = (heading[2] ?? '').replace(/[ \t]+#+[ \t]*$/, '').trim()
    headings.push({ level: heading[1].length, title, line: index + 1, start, end: offset })
  }
  return headings
}

function sectionNotUnique(matches, selector, { preset, contribution, artifact }) {
  const diagnostic = {
    code: matches.length ? 'SECTION_AMBIGUOUS' : 'SECTION_NOT_FOUND', preset,
    contribution, artifact, selector, match_count: matches.length,
    candidates: matches.map(({ title, line }) => ({ heading: title, line })),
    remediation: matches.length ? 'Make the target heading anchors unique.' : 'Check the selector and current target headings.',
  }
  return new Error(JSON.stringify(diagnostic))
}

export function replaceMarkdownSection(content, replacement, selector, context) {
  validateSelector('replace-section', selector, true)
  const headings = scanMarkdownHeadings(content)
  const matches = headings.filter(heading => markdownAnchor(heading.title) === selector)
  if (matches.length !== 1) {
    throw sectionNotUnique(matches, selector, context)
  }
  const target = matches[0]
  const bodyEnd = headings.find(heading => heading.start > target.end && heading.level <= target.level)?.start ?? content.length
  let body = replacement
  if (body && target.end === content.length && !/[\r\n]$/.test(content) && !/^[\r\n]/.test(body)) {
    const newline = content.includes('\r\n') ? '\r\n' : '\n'
    body = newline + body
  }
  if (body && bodyEnd < content.length && !/[\r\n]$/.test(body)) body += content.slice(bodyEnd - 1, bodyEnd)
  return content.slice(0, target.end) + body + content.slice(bodyEnd)
}

function option(args, name) {
  const index = args.indexOf(name)
  if (index < 0 || !args[index + 1]) throw new Error(`Missing ${name}`)
  return args[index + 1]
}

async function main(args) {
  const [command, ...rest] = args
  if (command === 'preset') {
    const manifest = await readFile(option(rest, '--manifest'), 'utf8')
    const result = readPresetTemplate(manifest, option(rest, '--template'))
    process.stdout.write(`${result.found ? 'found' : 'absent'}\t${result.strategy}\t${Buffer.from(result.file).toString('base64')}\t${Buffer.from(result.selector).toString('base64')}\n`)
    return
  }
  if (command === 'replace-section') {
    const selectorIndex = rest.indexOf('--selector-base64')
    if (selectorIndex < 0 || !rest[selectorIndex + 1]) throw new Error('Missing --selector-base64')
    const selector = Buffer.from(rest[selectorIndex + 1], 'base64').toString('utf8')
    const content = await readFile(option(rest, '--input'), 'utf8')
    const replacement = await readFile(option(rest, '--replacement'), 'utf8')
    const output = replaceMarkdownSection(content, replacement, selector, {
      preset: option(rest, '--preset'), contribution: option(rest, '--contribution'), artifact: option(rest, '--artifact'),
    })
    await writeFile(option(rest, '--output'), output, 'utf8')
    return
  }
  throw new Error(`Unknown command ${command ?? ''}`)
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2)).catch(error => {
    process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`)
    process.exitCode = 2
  })
}
