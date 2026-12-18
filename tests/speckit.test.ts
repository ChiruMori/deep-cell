import { describe, expect, it } from 'vitest'
import { readPresetTemplate, replaceMarkdownSection, validateSelector } from '../.specify/scripts/powershell/speckit-helper.mjs'

describe('Speckit 的 Node.js 文档辅助工具', () => {
  it('解析并校验预设模板的合成策略', () => {
    const manifest = `provides:\n  templates:\n    - type: template\n      name: spec\n      file: templates/spec.md\n      strategy: replace-section\n      selector: project-goals\n`
    expect(readPresetTemplate(manifest, 'spec')).toEqual({
      found: true, strategy: 'replace-section', file: 'templates/spec.md', selector: 'project-goals',
    })
    expect(() => readPresetTemplate('provides: { templates: [{ type: script, name: x, file: x, strategy: append }] }', 'x'))
      .toThrow('invalid manifest script strategy')
  })

  it('仅替换目标标题正文并忽略代码围栏、注释与 frontmatter', () => {
    const source = [
      '---', 'title: Demo', '---', '# Goals', '旧内容', '', '```md', '# goals', '```',
      '<!--', '# goals', '-->', '# Keep', '保留', '',
    ].join('\n')
    const result = replaceMarkdownSection(source, '新内容', 'goals', {
      preset: 'demo', contribution: 'patch.md', artifact: 'spec',
    })
    expect(result).toContain(['# Goals', '新内容'].join('\n'))
    expect(result).toContain('# Keep\n保留')
    expect(result).not.toContain('# goals')
  })

  it('遇到缺失或重复锚点时给出可诊断错误', () => {
    expect(() => replaceMarkdownSection('# A\n', 'x', 'missing', {
      preset: 'demo', contribution: 'x.md', artifact: 'spec',
    })).toThrow(/SECTION_NOT_FOUND/)
    expect(() => replaceMarkdownSection('# A\n# A\n', 'x', 'a', {
      preset: 'demo', contribution: 'x.md', artifact: 'spec',
    })).toThrow(/SECTION_AMBIGUOUS/)
    expect(() => validateSelector('replace-section', 'Upper', true)).toThrow()
  })
})
