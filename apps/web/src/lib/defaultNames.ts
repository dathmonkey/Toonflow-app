import { locale, translate } from "@toonflow/i18n/vue";

// Default names become real file and folder names, so follow the interface language
// instead of always using the Chinese source text.
const isChinese = () => locale.value.startsWith("zh");

export function defaultFolderName() {
  return isChinese() ? "新建文件夹" : "New folder";
}

export function defaultCanvasName(number: number) {
  return isChinese() ? `画布${number}` : `${translate("画布")} ${number}`;
}
