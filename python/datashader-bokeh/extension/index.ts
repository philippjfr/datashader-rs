import {version} from "@bokehjs/version"
import {register_models} from "@bokehjs/base"
import {DatashaderCurve} from "./datashader_curve"
import {DatashaderRenderer} from "./datashader_renderer"
import {DatashaderHoverTool} from "./datashader_hover_tool"
import {DatashaderLabels} from "./datashader_labels"
import {DatashaderBoxSelectTool, DatashaderLassoSelectTool, DatashaderTapTool} from "./datashader_select_tools"

const DatashaderBokeh = {DatashaderCurve, DatashaderRenderer, DatashaderHoverTool, DatashaderLabels, DatashaderBoxSelectTool, DatashaderLassoSelectTool, DatashaderTapTool}

// Keep in sync with the bokeh pin in pyproject.toml and @bokeh/bokehjs in package.json. The
// extension links against BokehJS internals, which change between minor releases.
const BOKEH_MINOR = "3.10"

if (version.split(".").slice(0, 2).join(".") != BOKEH_MINOR) {
  console.error(`datashader-bokeh was built for BokehJS ${BOKEH_MINOR}.x but BokehJS ${version} is loaded`)
}

export {DatashaderBokeh}
register_models(DatashaderBokeh as unknown as {[key: string]: unknown})
