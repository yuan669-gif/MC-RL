import {Presentation} from 'file:///C:/Users/NewAdmin/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs'
const slide=Presentation.create().slides.add()
for(let obj of [slide.speakerNotes,slide.speakerNotes.textFrame,slide.speakerNotes.textFrame?.paragraphs])if(obj)console.log(Object.getOwnPropertyNames(Object.getPrototypeOf(obj)))
