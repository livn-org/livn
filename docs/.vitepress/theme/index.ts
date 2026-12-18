import DefaultTheme from "vitepress/theme";
import PyodideWidget from "./PyodideWidget.vue";
import WorldsBaselines from "./WorldsBaselines.vue";
import WorldsExplorer from "./WorldsExplorer.vue";
import WorldsProtocolDiagram from "./WorldsProtocolDiagram.vue";

export default {
    extends: DefaultTheme,
    enhanceApp({ app }) {
        app.component("PyodideWidget", PyodideWidget);
        app.component("WorldsBaselines", WorldsBaselines);
        app.component("WorldsExplorer", WorldsExplorer);
        app.component("WorldsProtocolDiagram", WorldsProtocolDiagram);
    },
};
