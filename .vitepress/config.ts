import { defineConfig } from "vitepress";

export default defineConfig({
  base: "/memory-bench/",
  lang: "zh-CN",
  title: "Companion Memory",
  description: "长期数字伴侣 / 数字永生 Agent 记忆系统评测基准：Tree & Line、显隐性探针与混合工作流抗污染。",

  head: [["link", { rel: "icon", type: "image/png", href: "/memory-bench/assets/memu-icon.png" }]],

  themeConfig: {
    logo: "/assets/memu-icon.png",

    nav: [
      { text: "🏠 首页", link: "/" },
      { text: "🧭 项目背景", link: "/guide/background" },
      { text: "📖 序章", link: "/guide/prologue" },
      { text: "🗂️ StoryTalk 题库", link: "/guide/storytalk" },
      { text: "📚 Bench 参考", link: "/guide/references" },
    ],

    sidebar: {
      "/guide/": [
        {
          text: "🧭 核心规范",
          items: [
            { text: "项目背景：我们要做什么", link: "/guide/background" },
            { text: "序章：为什么重做长期记忆评测", link: "/guide/prologue" },
          ],
        },
        {
          text: "🗂️ 评测集与设计",
          items: [
            { text: "StoryTalk 题库与污染规则", link: "/guide/storytalk" },
            { text: "参考了哪些 Bench", link: "/guide/references" },
          ],
        },
      ],
    },

    socialLinks: [
      { icon: "github", link: "https://github.com/XnneHangLab/memory-bench" },
    ],

    outline: { level: "deep", label: "📑 目录" },
    docFooter: { prev: "⬅️ 上一篇", next: "下一篇 ➡️" },
    lastUpdated: { text: "🕐 最后更新" },
    search: { provider: "local" },
  },

  lastUpdated: true,
});
