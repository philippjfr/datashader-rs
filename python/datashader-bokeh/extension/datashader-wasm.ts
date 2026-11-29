// Stands in for the `datashader-wasm` package inside the bundle. datashader-js/src/wasm.js
// registers a default loader with `import('datashader-wasm')`, which `bokeh build` links
// statically; that entry locates the .wasm with `import.meta.url`, a syntax error in Bokeh's
// classic-script bundle. The linker looks up bare module names in the compiled sources
// before node_modules, so this module takes the name and points it at the inline build.
export * from "datashader-wasm/pkg/datashader_wasm_inline.js"
export {default} from "datashader-wasm/pkg/datashader_wasm_inline.js"
