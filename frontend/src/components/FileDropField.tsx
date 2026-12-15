import { useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

interface FileDropFieldProps {
  label: string;
  accept: string;
  hint: string;
  disabled?: boolean;
  onFile: (file: File) => void;
}

export function FileDropField({ label, accept, hint, disabled = false, onFile }: FileDropFieldProps) {
  const [dragging, setDragging] = useState(false);

  function handleInputChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0];
    if (selected) {
      onFile(selected);
    }
    event.target.value = "";
  }

  function handleDragOver(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    if (!disabled) {
      setDragging(true);
    }
  }

  function handleDragLeave(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
  }

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
    if (disabled) {
      return;
    }
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) {
      onFile(dropped);
    }
  }

  return (
    <label
      className={`field drop-field${dragging ? " drop-field-active" : ""}`}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <span>{label}</span>
      <input type="file" accept={accept} onChange={handleInputChange} disabled={disabled} />
      <span className="field-hint">{hint}</span>
      <span className="drop-hint">Click to browse or drag and drop one file here.</span>
    </label>
  );
}
