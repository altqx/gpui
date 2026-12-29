use accesskit::{
    ActionHandler, ActionRequest, ActivationHandler, Node, NodeId, Role, Toggled, Tree, TreeId,
    TreeUpdate,
};

use super::{table::names, *};

const WINDOW: NodeId = NodeId(0);
const RADIOS: NodeId = NodeId(1);
const LEFT: NodeId = NodeId(2);
const RIGHT: NodeId = NodeId(3);
const GRID: NodeId = NodeId(4);
const ROW: NodeId = NodeId(5);
const CELL: NodeId = NodeId(6);
const OTHER_CELL: NodeId = NodeId(7);
const FILES: NodeId = NodeId(8);
const FILE: NodeId = NodeId(9);
const INPUT: NodeId = NodeId(10);

struct NullActionHandler;

impl ActionHandler for NullActionHandler {
    fn do_action(&mut self, _request: ActionRequest) {}
}

struct SelectionActivationHandler;

impl ActivationHandler for SelectionActivationHandler {
    fn request_initial_tree(&mut self) -> Option<TreeUpdate> {
        let node = |role, label: &str, children: &[NodeId]| {
            let mut node = Node::new(role);
            node.set_label(label);
            node.set_children(children.to_vec());
            node
        };
        let radio = |label, toggled| {
            let mut radio = node(Role::RadioButton, label, &[]);
            radio.set_toggled(toggled);
            radio
        };
        let cell = |label, selected| {
            let mut cell = node(Role::GridCell, label, &[]);
            cell.set_selected(selected);
            cell
        };
        let mut file = node(Role::TreeItem, "File", &[]);
        file.set_level(1);
        let mut input = node(Role::TextInput, "Input", &[]);
        input.set_value("before");
        Some(TreeUpdate {
            nodes: vec![
                (
                    WINDOW,
                    node(Role::Window, "Window", &[RADIOS, GRID, FILES, INPUT]),
                ),
                (RADIOS, node(Role::RadioGroup, "Radios", &[LEFT, RIGHT])),
                (LEFT, radio("Left", Toggled::False)),
                (RIGHT, radio("Right", Toggled::True)),
                (GRID, node(Role::Grid, "Grid", &[ROW])),
                (ROW, node(Role::Row, "Row", &[CELL, OTHER_CELL])),
                (CELL, cell("Cell", true)),
                (OTHER_CELL, cell("Other cell", false)),
                (FILES, node(Role::Tree, "Files", &[FILE])),
                (FILE, file),
                (INPUT, input),
            ],
            tree: Some(Tree::new(WINDOW)),
            tree_id: TreeId::ROOT,
            focus: WINDOW,
        })
    }
}

#[test]
fn clients_read_selection_and_level_and_cannot_set_malformed_text() -> Result<()> {
    scope(
        "Selection test",
        SelectionActivationHandler,
        NullActionHandler,
        |s| unsafe {
            let root = s.uia.ElementFromHandle(s.window.0)?;
            let find = |name: &str| {
                let is_named = s
                    .uia
                    .CreatePropertyCondition(UIA_NamePropertyId, &name.into())?;
                root.FindFirst(TreeScope_Descendants, &is_named)
            };

            for (container, selected) in [("Radios", "Right"), ("Grid", "Cell")] {
                let selection: IUIAutomationSelectionPattern =
                    find(container)?.GetCurrentPatternAs(UIA_SelectionPatternId)?;
                assert_eq!(names(&selection.GetCurrentSelection()?)?, [selected]);
            }

            let file: IUIAutomationElement4 = find("File")?.cast()?;
            assert_eq!(file.CurrentLevel()?, 1);

            let input: IUIAutomationValuePattern =
                find("Input")?.GetCurrentPatternAs(UIA_ValuePatternId)?;
            assert!(input.SetValue(&BSTR::from_wide(&[0xD83D])).is_err());
            assert_eq!(input.CurrentValue()?.to_string(), "before");
            Ok(())
        },
    )
}
