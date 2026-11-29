// Package configfile reads a single JSON document, rejecting misspelled fields.
package configfile

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

func Read(path string, dst any) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	dec := json.NewDecoder(file)
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return fmt.Errorf("%s: expected a single JSON document", path)
	}
	return nil
}
