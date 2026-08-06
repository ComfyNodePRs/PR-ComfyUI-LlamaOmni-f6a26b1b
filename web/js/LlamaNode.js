import { app } from "/scripts/app.js";

// Nodes carrying their own `url` widget, which drives the model dropdown.
const NODES_WITH_URL = ["LlamaConnectivity"];

app.registerExtension({
  name: "Comfy.LlamaOmniNode",
  aboutPageBadges: [
    {
      label: "ComfyUI-LlamaOmni",
      url: "https://github.com/ckinpdx/ComfyUI-LlamaOmni",
      icon: "pi pi-github",
    },
  ],
  async beforeRegisterNodeDef(nodeType, nodeData, app) {
    if (!NODES_WITH_URL.includes(nodeData.name)) return;

    const originalNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = async function () {
      if (originalNodeCreated) originalNodeCreated.apply(this, arguments);

      const urlWidget = this.widgets.find((w) => w.name === "url");
      const modelWidget = this.widgets.find((w) => w.name === "model");
      if (!urlWidget || !modelWidget) return;

      const refreshButton = this.addWidget("button", "🔄 Reconnect");

      const fetchModels = async (url) => {
        const response = await fetch("/llamaomni/get_models", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url }),
        });
        if (!response.ok) throw new Error(response.statusText);
        const data = await response.json();
        // {models, error} since 1.0.1; a bare array from older builds.
        if (Array.isArray(data)) return { models: data, error: null };
        return { models: data.models || [], error: data.error || null };
      };

      const updateModels = async () => {
        refreshButton.name = "⏳ Fetching...";
        this.setDirtyCanvas(true);

        let models = [];
        let serverError = null;
        try {
          const res = await fetchModels(urlWidget.value);
          models = res.models;
          serverError = res.error;
        } catch (error) {
          console.error("[LlamaOmni] error fetching models:", error);
          app.extensionManager.toast.add({
            severity: "error",
            summary: "llama-server connection error",
            detail:
              "No response from " +
              urlWidget.value +
              ". Check llama-server / llama-swap is running on that port.",
            life: 5000,
          });
          refreshButton.name = "🔄 Reconnect";
          this.setDirtyCanvas(true);
          return;
        }

        // An empty list is a different failure from an unreachable server: the
        // server answered, it just has nothing configured. Say which.
        if (serverError) {
          // The server was NOT reached. Say that plainly rather than implying
          // it answered with an empty list.
          app.extensionManager.toast.add({
            severity: "error",
            summary: "llama-server not reachable",
            detail: serverError,
            life: 8000,
          });
        } else if (models.length === 0) {
          app.extensionManager.toast.add({
            severity: "warn",
            summary: "No models configured",
            detail:
              "The server answered but /v1/models is empty — llama-swap is running with no models in its config.",
            life: 6000,
          });
        }

        const prevValue = modelWidget.value;
        modelWidget.options.values = models;

        if (models.includes(prevValue)) {
          modelWidget.value = prevValue; // keep the saved selection
        } else if (models.length > 0) {
          modelWidget.value = models[0];
        }

        refreshButton.name = "🔄 Reconnect";
        this.setDirtyCanvas(true);
      };

      urlWidget.callback = updateModels;
      refreshButton.callback = updateModels;

      // Lets the widgets pick up their restored values from the page before we
      // read urlWidget.value, rather than the node definition's default.
      await (async () => {})();
      await updateModels();
    };
  },
});
