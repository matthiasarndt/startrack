# Architecture

Solid arrows show image flow; dotted arrows show package dependencies.
Post-processing is optional.

```mermaid
flowchart LR
    Raw[RAW data from telescope] --> Registration[registration: RegistrationEngine]
    Registration -->|writes| Stack[frame: FrameStack]
    Stack -->|read by| Integration[integration: IntegrationEngine]
    Integration -->|writes| TIFF[TIFF images]
    TIFF --> Post[post_processing]

    Registration -. uses .-> Frames["frame: ReferenceFrame<br/>frame: TargetFrame"]
    Frames -. uses .-> Astrometry[astrometry]
    Frames -. uses .-> Alignment[alignment]
```
